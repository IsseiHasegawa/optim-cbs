"""exp03 stream M stage 3, the descriptions after t* (spec 11-4d-2b, todo/todo9.md stage 3): the tools beside the
judgment's core (scripts/track3_muonh_s3_judge.py, spec 11-4d-2a). Spec sec. 2 has three commands. This file has
copy-open, and describe and figures for the parts Q1 and Q2 of sec. 2 (Q3 is listed in describe.json's not_implemented).

    copy-open <snapshot dir>   (Anvil, the tools' clone ~/soap-cbs-s3tools, $PROJECT/envs/soap/bin/python, right after
              2a's snapshot): refused before t* (nothing is read), when manifest.json is not 2a's (its schema), when the
              snapshot was taken before t*, without input/ledger/ and when input2b/ exists (it is never overwritten).
              For each run of the copy's ledgers whose role is one of L.COPY_ROLES (fixed runs are stage 2's copy),
              copies <sweep_out>/s3_steps.jsonl, <sweep_out>/cbs_events.jsonl and <work_dir>/gpu_clock.csv byte for byte
              into input2b/runs/<run_id>/ (sec. 4). No other name is opened and the runs' folders are never listed; the
              closed files' names are refused by name (sec. 1). A missing file is listed, not a stop; so is a file
              that changed while it was copied (a run still running after t*: the copy holds the bytes read). sacct's
              output goes into input2b/sacct.txt as it is; a failed sacct is recorded, not a stop.
              input2b/manifest2b.json records the rest. Everything is written into a temporary folder beside input2b/
              and renamed to it last, so input2b/ appears only whole.
    copy-open --dry --ledger-dir <dir>   (also before t*): the number of the stage-3 copy's runs in the ledgers of <dir>
              and, for each of the three names, how many are there and how many are missing. No run file is opened
              (only whether it is there), nothing is written, sacct is not run, and no run_id, label or ledger value is
              printed (people read it before t*).
    describe <snapshot dir> --judge-sha <file> --bstar-npz <file> [--precheck]   (Mac, the main working tree, .venv):
              refused before t*, with numpy other than 2.5.3, when the working tree is not clean, when the folder is
              not 2a's copy or was taken before t*, when out2b/ exists, when --judge-sha is neither the four files of
              out/ nor the three of out_ref/ with their SHA-256, and, with out/, when 2a's run() on the copy does not
              give out/'s summary.json and draws.npz (sec. 5). With out_ref/ (2a's G14) run()'s summary is compared
              with out_ref/summary.json by checks/11-4d-2a_ref/compare_summaries.py's compare (appendix A.3): if they
              agree, everything is computed as with out/; if not (or run() stops), only the values that do not depend
              on 2a's result are given, for the runs the copy's ledgers show complete by t* (sec. 5's other way); an
              exception of the comparison itself stops with nothing written (the class's name only).
              input2b/ and b* (the committed JSON and the npz) that fail their checks are not used and the values that
              need them are "cannot be computed" with the reason (sec. 4); the rest goes on. Writes
              <snapshot dir>/out2b/ (describe.json, table_t4.md, table_t4.csv, q.csv, time_runs.csv, dn_intervals.csv,
              f5.csv and f4_<level>.csv) through a temporary folder renamed last, never over an existing out2b/, and
              prints the summary. --precheck does all of it in memory, writes nothing and prints counts and fixed words
              only (no value, run_id or path), to know beforehand which ways the copy takes. It calls 2a's run(): on the
              real copy run it only after todo9's t* procedure 2 (vi), right before describe, never before the push of
              2 (iv) (todo9 999: no function of judge on the real copy before it; reading 42).
    figures <snapshot dir>   (Mac, the same): refused before t* and when the working tree is not clean; reads out2b/
              only and draws figure F4 of each level (not on sec. 5's other way, which has no f4_<level>.csv) and figure
              F5 into a new <snapshot dir>/fig2b_<UTC>/ with figures.json.
No argument changes the time, numpy's version or b*'s JSON (sec. 2). matplotlib is imported by figures only.
Exit codes: 0 done (copy-open also with missing files or a failed sacct), 1 refused or stopped (the reason is printed),
2 an error of the command line.
"""
import argparse
import bisect
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import re
import shutil
import socket
import stat
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s2_bstar as BS  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_calib as CAL  # noqa: E402
import track3_muonh_s3_judge as J  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402


INPUT2B_SCHEMA = "track3_muonh_s3_describe input2b v1"
CLOCK_FILE = "gpu_clock.csv"  # todo9_s3_anvil.sbatch: <run dir>/gpu_clock.csv, the run dir being the ledger's work_dir
# Sec. 4: the only names copy-open opens, each under the ledger's field named here
PLACE_OF = {S3.STEPS_FILE: "sweep_out", S3.EVENTS_FILE: "sweep_out", CLOCK_FILE: "work_dir"}
COPY_NAMES = tuple(PLACE_OF)
# Sec. 1: refused by name even if a caller passes them (the plans s3_plan_v<k>.json through L.PLAN_FILE)
CLOSED_NAMES = frozenset(("closed.tgz",) + S3.CLOSED_FILES_S3 + ML.CLOSED_FILES)
SACCT_TIMEOUT_S = 600  # a hung slurmdbd must not keep the copy from being written before the outage


def is_closed_name(name):
    return name in CLOSED_NAMES or L.PLAN_FILE.fullmatch(name) is not None


def check_name(name):
    """Secs. 1 and 4: a name is refused before anything is opened."""
    if is_closed_name(name):
        raise J.JudgeError(f"{name!r} is the name of a closed file or a plan (spec 11-4d-2b sec. 1): refused")
    if name not in COPY_NAMES:
        raise J.JudgeError(f"{name!r} is not one of the names copy-open copies {COPY_NAMES} (sec. 4): refused")


def place_of(rec, name):
    """The folder of the ledger that holds name (sweep_out or work_dir), or None if the ledger has none."""
    base = rec.get(PLACE_OF[name])
    return Path(base) if isinstance(base, str) and base else None


def is_there(path):
    """Whether path is a file, from its stat alone (no open). The error names no path: in --dry the paths hold the
    labels, which are not shown before t*."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        raise J.JudgeError(f"a run's file cannot be looked at ({type(e).__name__})") from None


def copy_named(src_dir, name, dst_dir):
    """Copies src_dir/name to dst_dir/name byte for byte (sec. 4) and returns the copy's SHA-256 and whether the source
    changed while it was copied. The copy must be the bytes read (JudgeError otherwise); a source that changed is only
    marked, since a run still running after t* appends to its three files."""
    check_name(name)
    src = Path(src_dir) / name
    check_name(Path(os.path.realpath(src)).name)  # a link named like one of the three to another file
    dst = Path(dst_dir) / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(src, "rb") as fi, open(dst, "xb") as fo:
        for block in iter(lambda: fi.read(1 << 20), b""):
            h.update(block)
            fo.write(block)
        fo.flush()
        os.fsync(fo.fileno())
    sha = J.sha256_file(dst)
    if sha != h.hexdigest():
        raise J.JudgeError(f"the copy of {src} is not the bytes read (SHA-256)")
    return sha, J.sha256_file(src) != sha


def sacct_argv():
    """Sec. 4's command, "$USER" as the shell expands it."""
    return ["sacct", "-X", "-P", "-u", os.environ.get("USER", ""), "-S", "2026-11-20", "-E", "now", "-o",
            "JobID,JobName%60,State,Start,End,Elapsed,AllocTRES%80,NodeList%40"]


def run_sacct(argv):
    """sacct's standard output as it is, and its exit code, standard error and error (sec. 4: a failure is written down,
    never a stop)."""
    try:
        p = subprocess.run(argv, capture_output=True, timeout=SACCT_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        return e.stdout or b"", dict(exit_code=None, error=f"TimeoutExpired: no exit within {SACCT_TIMEOUT_S} s",
                                     stderr=(e.stderr or b"").decode(errors="replace"))
    except OSError as e:  # no such command
        return b"", dict(exit_code=None, error=f"{type(e).__name__}: {e}", stderr="")
    return p.stdout, dict(exit_code=p.returncode, error=None, stderr=p.stderr.decode(errors="replace"))


def write_bytes(path, data):
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def copy_runs(ledger_dir):
    """The ledgers of the stage-3 copy's runs (sec. 4: roles L.COPY_ROLES), in L.load_runs's order."""
    try:
        recs = L.load_runs(ledger_dir)
    except (OSError, ValueError) as e:
        raise J.JudgeError(f"a ledger under {ledger_dir} cannot be read ({type(e).__name__})") from None
    return [r for r in recs if r.get("role_name") in L.COPY_ROLES]


def copy_open(snapshot_dir, now=None, head=None, porcelain=None, host=None):
    """The command copy-open: the guards, the copies, sacct and manifest2b.json (sec. 4). Returns input2b's path, the
    manifest and its SHA-256; JudgeError (nothing left behind) if refused or stopped."""
    now = now or datetime.now(timezone.utc)
    if not now > J.T_STAR:
        raise J.JudgeError(f"it is {now.isoformat()}, not after t* {J.T_STAR_TEXT}: nothing is read")
    snap = Path(snapshot_dir)
    man_path = snap / "manifest.json"
    man = J.read_json_file(man_path, "manifest.json")
    if not isinstance(man, dict) or man.get("schema") != J.SNAPSHOT_SCHEMA:
        raise J.JudgeError(f"{snap} is not a copy of 2a's snapshot (manifest.json's schema is not "
                           f"{J.SNAPSHOT_SCHEMA!r})")
    if not J.utc_time(man.get("snapshot_time_utc"), "the snapshot's time") > J.T_STAR:
        raise J.JudgeError(f"the snapshot was taken at {man.get('snapshot_time_utc')}, not after t*")
    ledger_dir = snap / "input" / "ledger"
    if not ledger_dir.is_dir():
        raise J.JudgeError(f"{ledger_dir} is not a folder")
    out = snap / "input2b"
    if out.exists():
        raise J.JudgeError(f"{out} exists; it is not overwritten")
    runs = copy_runs(ledger_dir)
    ids = [r.get("run_id") for r in runs]
    # each run_id names its own folder input2b/runs/<run_id>/
    bad = sorted({str(x) for x in ids if not isinstance(x, str) or L.RUN_ID_COPY.fullmatch(x) is None
                  or ids.count(x) > 1})
    if bad:
        raise J.JudgeError(f"run_ids of the copy's ledgers that do not name one stage-3 copy run each: {bad}")
    head = head or J.git("rev-parse", "HEAD").strip()
    porcelain = J.git("status", "--porcelain") if porcelain is None else porcelain
    host = host or socket.gethostname()
    man_sha = J.sha256_file(man_path)
    tmp = snap / f".{out.name}.partial-{os.getpid()}-{os.urandom(4).hex()}"
    tmp.mkdir()
    try:
        files, missing = [], []
        for rec in runs:
            rid = rec["run_id"]
            for name in COPY_NAMES:
                base = place_of(rec, name)
                if base is None or not is_there(base / name):
                    missing.append(dict(run_id=rid, name=name, orig=None if base is None else str(base / name)))
                    continue
                sha, changed = copy_named(base, name, tmp / "runs" / rid)
                files.append(dict(run_id=rid, name=name, orig=str(base / name), copy=f"input2b/runs/{rid}/{name}",
                                  sha256=sha, source_changed=changed))
        argv = sacct_argv()
        text, result = run_sacct(argv)
        write_bytes(tmp / "sacct.txt", text)
        sacct = dict(argv=argv, **result, copy="input2b/sacct.txt", sha256=J.sha256_file(tmp / "sacct.txt"))
        manifest = dict(schema=INPUT2B_SCHEMA, copy_open_time_utc=now.astimezone(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"), t_star=J.T_STAR_TEXT, tools_head=head, tools_clean=not porcelain.strip(),
            hostname=host, snapshot_manifest_sha256=man_sha, snapshot_time_utc=man["snapshot_time_utc"],
            roles=list(L.COPY_ROLES), names=list(COPY_NAMES), n_runs=len(runs), files=files, missing=missing,
            sacct=sacct)
        data = (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode()
        write_bytes(tmp / "manifest2b.json", data)
        # os.rename would replace an empty input2b/ on POSIX
        if out.exists():
            raise J.JudgeError(f"{out} exists; it is not overwritten")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out, manifest, hashlib.sha256(data).hexdigest()


def copy_lines(out, manifest, sha):
    """The console of copy-open: counts, the missing files, sacct's result, manifest2b.json (no value, no content)."""
    n, files, missing, s = manifest["n_runs"], manifest["files"], manifest["missing"], manifest["sacct"]
    lines = [f"runs of the stage-3 copy (roles {', '.join(L.COPY_ROLES)}): {n}",
             f"files copied: {len(files)} of {len(COPY_NAMES) * n}",
             f"files missing (listed in manifest2b.json, not a stop): {len(missing)}"]
    lines += [f"  {m['run_id']} {m['name']} {m['orig']}" for m in missing]
    changed = [f for f in files if f["source_changed"]]
    if changed:
        lines.append(f"files that changed while they were copied (the copy holds the bytes read; a run still "
                     f"running?): {len(changed)}")
        lines += [f"  {f['run_id']} {f['name']}" for f in changed]
    if s["exit_code"] == 0:
        lines.append(f"sacct: exit code 0, input2b/sacct.txt sha256 {s['sha256']}")
    else:
        why = s["error"] if s["exit_code"] is None else f"exit code {s['exit_code']}"
        lines.append(f"sacct FAILED ({why}); its output and error are in input2b/sacct.txt and manifest2b.json "
                     f"(not a stop)")
    lines.append(f"manifest2b.json: {out / 'manifest2b.json'} sha256 {sha}")
    return lines


def dry(ledger_dir):
    """Sec. 4's --dry: the number of runs and, per name, how many files are there and missing (stat only)."""
    ledger_dir = Path(ledger_dir)
    if not ledger_dir.is_dir():
        raise J.JudgeError(f"{ledger_dir} is not a folder")
    runs = copy_runs(ledger_dir)
    counts = {name: [0, 0] for name in COPY_NAMES}
    for rec in runs:
        for name in COPY_NAMES:
            base = place_of(rec, name)
            counts[name][0 if base is not None and is_there(base / name) else 1] += 1
    return len(runs), counts


def dry_lines(ledger_dir, n, counts):
    lines = [f"copy-open --dry: the ledgers in {ledger_dir} (no run file opened, nothing written, sacct not run)",
             f"runs of the stage-3 copy (roles {', '.join(L.COPY_ROLES)}): {n}"]
    lines += [f"{name}: there {a}, missing {b}" for name, (a, b) in counts.items()]
    return lines


# ============================================================================= describe (Q1 and Q2 of sec. 2)

DESCRIBE_SCHEMA = "track3_muonh_s3_describe describe v1"
SCOPE = "Q1+Q2"
OUT2B = "out2b"
# Sec. 4: the committed b* JSON (its path and SHA-256 are no argument) and the SHA-256 of the npz given by --bstar-npz
BSTAR_JSON_FILE = "experiments/exp03_track3_baseline/results/todo9_s2_bstar.json"
BSTAR_JSON_SHA256 = "a74720cca631fd4844b3ec9d1c9db37a7f0e3ca2b64e32a44774561ff2d03ee2"
BSTAR_NPZ_SHA256 = "7efcfafcb22695242f4fb7b6f70eeee40bd07fd0a64a9dc3754ad8044dc83b98"
# Sec. 4 and todo9's t* procedure 2 (iv): `shasum -a 256 out/judge.json out/table.md out/draws.npz out/summary.json`
JUDGE_FILES = ("out/judge.json", "out/table.md", "out/draws.npz", "out/summary.json")
# Reading 21: the reference implementation's three files (scripts/track3_muonh_s3_judge_ref.py's docstring)
REF_FILES = ("out_ref/summary.json", "out_ref/ref_detail.json", "out_ref/ref_meta.json")
# Reading 22: appendix A.3's comparison, the same code as todo9's t* procedure 2 (vi), loaded by its path
COMPARE_FILE = "checks/11-4d-2a_ref/compare_summaries.py"
TOOL_REPO = Path(__file__).resolve().parent.parent
SHA_LINE = re.compile(r"(?P<sha>[0-9a-f]{64})  (?P<path>[^\r\n]+)")
# Sec. 3 (H13): t(B) of the time table (the copy's T_STEP) and c(B) of todo9's time job (its column c, three batches)
T_TABLE = S3.T_STEP
C_TABLE = {131072: 57.916, 524288: 58.060, 2097152: 57.702}
QUARTER = 131072  # 1/4x
F_BAND = {"0929": math.sqrt(1.519), "0975": math.sqrt(2.190)}  # sec. 3: the band [1/f, f] of q
ESTIMATOR_ROLES = (("muonh_up", "adapt_up"), ("s1_d0", "adapt_s1"))  # sec. 6
OK_STATUS = ("ok", "ok_undecided_after_knee")  # 11-3d's b* with a value
BOUND_STATUS = ("below_range", "above_range", "undetermined", "between_coordinates")
F4_STEP = 1000  # the curves of F4 are drawn through every 1,000th grid number (ln 2 / 100) and their points

# Sec. 6: the outcomes and words of q
OUT = J.OUT  # 出た
CANNOT = J.CANNOT  # 行えなかった
NOT_REC = "計算できない（記録の不整合）"
NOT_BSTAR = "計算できない（b*の入力の照らしに外れた）"
Q_BOUND, Q_NO_IV = "決まらない（b*が界か未定）", "決まらない（未定が2.5%を超えた）"
S1_IN, S1_OUT, S1_ACROSS, S1_NO_IV, S1_BOUND = "帯の中", "帯の外", "帯の端をまたぐ", "区間なし", "b*が界か未定"
Q_YES = "副（推定量の価値）は支持された"
DRAWS_0013 = "0.0013だけ（σ̂なし）"
CLASS_TEXT = {"excluded": "外す", "data": "データの理由", "missing": "欠けた点"}
Q3 = "Q3：時間が余ったときだけの項目（仕様2節）で、作っていない"
# Reading 36: Q3's four items only
NOT_IMPLEMENTED = (
    ("σとσ_stepsを信頼上限に置いたDの区間", "12", Q3),
    ("Wの揺れを入れたqの区間（w_spread_interval）", "6", Q3),
    ("印のない区間のSMクロックと電力の中央値", "8.4", Q3),
    ("sacctによる占有GPU時間と重なった自分のjob", "8.3", Q3),
)
# Sec. 6: written with q in the console, describe.json and table_t4.md
Q_STATEMENTS = (
    "1. 副の判定はRQ2（H2）と同じb*の引きを使うので独立な証拠ではない（todo9 723行）。",
    "2. Wを引かないので、qの区間の上端÷下端はρ_obsの区間の上端÷下端と同じになる。そのため「支持」は、ρ_obsの区間の上端÷下端が"
    "f²（0.929で1.519、0.975で2.190）以下の水準でしか起こりえず、Wによらない。読み方：R＝W比×（参考の行のR）なので、判定は、W比が"
    "[1/(f·参考の下端), f/参考の上端]に入るかと同じ。",
    "3. todo9 R2の3の言えないこと（08:13 EST）のとおり段階2のb*が水準のあいだで大きく変わらないとき、平均batchを水準で変えない規則でも"
    "帯に入りうる（参考の行）。「支持」はb*の変化を追えたことを示さない。",
    "4. qの区間はWのrunごとの揺れを含まない（3.3の2のとおり。揺れを入れた区間はQ3の記述で、作っていない）。帯の幅はln fで0.209"
    "（0.929）・0.392（0.975）。WはAnvilのrun、b*はBridges-2のrunから出すので、クラスタをまたぐ比。",
)
# Sec. 13: the notes of T4 and F4
T4_NOTES = (
    "時計の外の費用（決定13）：固定は段階2の掃引と事後に選ぶ最小の点、適応はθの較正とLRの規則、単純な増加は開始の時点の較正。",
    "todo9 642行の言えないこと：1枚の実時間で適応batchが約20%不利になるのは、推定を別のprobeで測る実装の選択による。長沼らは各rankの"
    "勾配を使うので、この費用はほぼかからない。",
    "基準の水準の固定batchは1/4×〜2×の4点（4×はない）。",
    "長沼らの指標：長沼らは「小さい固定batchの最終lossまで」、ここは「共通の目標3.28まで」（3.3の5）。",
    "時間は時間の表（todo9の時間の専用jobの結果、node w004）のt(B)・c(B)から計算した1枚の時間で、Anvilのrunの時計ではない。",
)
F4_NOTES = ("十字は周辺の区間で、2つは一緒に動く", "DはAnvilの曲線と比べた（R2の6）")
F4_NOTE_BASE = "基準の水準のAnvilの点は1/4×〜2×の4点（4点の節）"

# Q2. Sec. 3 and reading 25: the 8-card time's delta = #37's 8-card public log (148.7-150.8 ms/step) - t(1x) / 8
PUBLIC_8_S = (0.1487, 0.1508)
# Reading 24: the values sec. 5's other way does not give
NOT_SHOWN = "出さない（2aの正本が参照実装の出力で、judgeのrun()と合わない）"
NO_PROBE = "計算できない（probeがない）"  # reading 39 (ii)
FILE_NONE = "ファイルなし"
# Readings 28-31: why a run's file of input2b/ is not used (the kind, written in the field as ファイルなし（…）)
FILE_KINDS = {"input2b_absent": "input2b/がない", "input2b_not_used": "input2b/全体を使わない",
              "source_changed": "copy-openの間に元のファイルが変わった（source_changed）",
              "steps_differ": "このrunのs3_steps.jsonlがdnの列と違う", "missing": "copy-openのmissing[]に載っている",
              "not_listed": "manifest2b.jsonに載っていない", "unreadable": "読めない"}
D_ITEMS = ("a", "b", "c", "d", "e")
T4_NOTES_Q2 = (
    "8枚の計算した時間（決定13、8.2節）：下端はすべてのstepでt(B)/8＋δ_下、probeはc/8。上端は、B≥1×でt(B)/8＋δ_上、B＜1×で"
    "t₈(1×)の上端、probeはc。δ＝（#37の8枚の公開log 148.7〜150.8 ms/step）−t(1×)/8（t(1×)は時間の表の1.096秒）。"
    "1×未満の8枚の時間は幅でしか出ない。通信の量がbatchによらないとみる仮定つき（決定13）。",
    "構成の8枚の時間は、runごとの下端・上端それぞれのlnを、8.1と同じxs（Tの昇順）で2aの点の値のln T*に内挿した幅で、引きの区間は"
    "作らない。学習の部分とprobeの部分も、それぞれのlnを同じ形で内挿して並べる。部分の内挿の和は、全体の内挿と同じにならない。",
    "固定の各点の8枚の時間はK*の点の値×t₈(B)の下端・上端。最速の点の幅は[各点の下端の最小, 各点の上端の最小]（2つの端の"
    "batchは違いうる）。",
    "幅の大半はprobeの[c/8, c]から来る（8.2節）ので、学習の部分とprobeの部分を分けて並べた。",
    "時計（8.3節）は同期しない値で、最後の1 stepの分を含まない。評価と起動の合計はledgerのelapsed_s−時計（保存はない）。",
    "8.4節の内挿の欄（表にないBの区間）は事前の決め（spec 11-4aの10節のE）にない記録で、主の時間も印の定義も変えない。",
)
CLOCK_FORMAT = "%Y/%m/%d %H:%M:%S"  # gpu_clock.csv's first column (the check tool's clock_by_interval)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def first_label(role, level):
    return f"{role}_mu{level}_T{L.T_FIRST}"


def jvalue(x):
    """describe.json's form: None for nan, "inf" for +inf (as 11-3d's jnum), Fractions as floats."""
    if isinstance(x, dict):
        return {str(k): jvalue(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jvalue(v) for v in x]
    if isinstance(x, Fraction):
        x = float(x)
    if isinstance(x, float):
        return BS.jnum(x)
    return x


# ----------------------------------------------------------------------------- the canonical copy of 2a (secs. 4, 5)

def read_judge_sha(path, snap):
    """Sec. 4 and the requests' readings 5 and 21: lines of `shasum -a 256` (64 hex digits, two spaces, a path relative
    to the copy). Exactly the four files of out/ gives out/, exactly the three of out_ref/ gives out_ref/; anything
    else is refused, and so is a file whose SHA-256 is not the recorded one."""
    try:
        text = Path(path).read_bytes().decode()  # not read_text: a CR must stay and be refused
    except (OSError, ValueError) as e:
        raise J.JudgeError(f"--judge-sha {path} cannot be read ({type(e).__name__})") from None
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    recs = []
    for i, line in enumerate(lines, 1):
        m = SHA_LINE.fullmatch(line)
        if m is None:
            raise J.JudgeError(f"--judge-sha line {i} is not '<SHA-256>  <path>' (shasum -a 256)")
        rel = PurePosixPath(m["path"])
        if rel.is_absolute() or ".." in rel.parts or "\\" in m["path"]:
            raise J.JudgeError(f"--judge-sha line {i}: {m['path']!r} is not a path relative to the copy")
        recs.append((m["sha"], m["path"]))
    paths = [p for _, p in recs]
    if len(set(paths)) != len(paths):
        raise J.JudgeError("--judge-sha names a path twice")
    if len(paths) == len(JUDGE_FILES) and set(paths) == set(JUDGE_FILES):
        kind = "out/"
    elif len(paths) == len(REF_FILES) and set(paths) == set(REF_FILES):
        kind = "out_ref/"
    else:
        raise J.JudgeError(f"--judge-sha is not the four files {', '.join(JUDGE_FILES)} nor the three files "
                           f"{', '.join(REF_FILES)}")
    for want, rel in recs:
        f = snap / rel
        if not f.is_file() or J.sha256_file(f) != want:
            raise J.JudgeError(f"{rel} is missing or its SHA-256 is not the one recorded in --judge-sha (sec. 4)")
    return dict(kind=kind, files={p: s for s, p in sorted(recs, key=lambda x: x[1])})


def check_canonical(snap, res):
    """Sec. 5: run()'s summary is out/summary.json (as JSON) and its draws are out/draws.npz (nan equal to nan)."""
    theirs = J.read_json_file(snap / "out" / "summary.json", "out/summary.json")
    if json.loads(json.dumps(res["summary"], allow_nan=False)) != theirs:
        raise J.JudgeError("2a's run() on this copy does not give out/summary.json (sec. 5): nothing written")
    try:
        with np.load(snap / "out" / "draws.npz", allow_pickle=False) as z:
            have = {name: z[name] for name in z.files}
    except (OSError, ValueError) as e:
        raise J.JudgeError(f"out/draws.npz cannot be read ({type(e).__name__})") from None
    mine = res["_draws"]
    same = set(have) == set(mine)
    for name in sorted(set(have) & set(mine)) if same else ():
        try:
            same = same and np.array_equal(have[name], mine[name], equal_nan=True)
        except TypeError:
            same = False
    if not same:
        raise J.JudgeError("2a's run() on this copy does not give out/draws.npz (sec. 5): nothing written")


# Reading 24 (correction 1): with out_ref/, run() stopping on any Exception is the other way too (out_ref/ is the
# canonical copy mostly when judge could not write out/, maybe by its own error); with out/ a stop of run() stops
RUN_STOPS = (Exception,)


def load_compare(path):
    """Reading 22: compare(j, r) of compare_summaries.py, loaded by its path (importlib; sys.path is not changed: the
    file runs nothing outside its __main__ block), and the file's SHA-256."""
    spec = importlib.util.spec_from_file_location("compare_summaries_11_4d_2a", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compare, J.sha256_file(path)


def check_ref(snap, res, run_error, compare_path):
    """Readings 22-24: run()'s summary (through JSON, as check_canonical) against out_ref/summary.json by appendix
    A.3's compare. The record holds whether they agree, the number of differences and the fields' names (the text of
    each difference before its first ': '), never a value; a run() that stopped does not agree (the exception's name
    only). An exception while comparing stops with nothing written (fix 1, G1): out_ref/summary.json's SHA-256 was
    checked, so it is mostly a form that compare does not take, for the user to look at."""
    compare, sha = load_compare(compare_path)
    out = dict(file=COMPARE_FILE, sha256=sha, agree=False, n_differences=None, fields=[], run_error=run_error)
    if run_error is not None:
        return out
    try:
        j = json.loads(json.dumps(res["summary"], allow_nan=False))
        r = json.loads((snap / "out_ref" / "summary.json").read_text())
        problems = compare(j, r)
    except Exception as e:  # noqa: BLE001 - the class's name only: the exception's text may hold a value
        raise J.JudgeError(f"A.3の比べが例外で止まった（{type(e).__name__}）。out_ref/summary.jsonとcompareの形を確かめる。"
                           "何も書いていない") from None
    return dict(out, agree=not problems, n_differences=len(problems),
                fields=[p.split(": ", 1)[0] for p in problems])


# ----------------------------------------------------------------------------- input2b/ (sec. 4, 8.0, reading 3)

def read_input2b(snap):
    """input2b/ and its manifest: whether it is used and why not, the files by (run_id, name), the missing ones and the
    runs with a file that changed while copy-open copied it."""
    d = snap / "input2b"
    out = dict(used=False, reason=None, manifest2b_sha256=None, files={}, missing=[], changed=set(), kind=None)
    if not d.exists():
        return dict(out, reason="input2b/がない", kind="absent")
    try:
        raw = (d / "manifest2b.json").read_bytes()
        man = json.loads(raw)
    except (OSError, ValueError):
        return dict(out, reason="manifest2b.jsonが読めない", kind="manifest_unreadable")
    out["manifest2b_sha256"] = sha_bytes(raw)
    if not isinstance(man, dict) or man.get("schema") != INPUT2B_SCHEMA:
        return dict(out, reason=f"manifest2b.jsonのschemaが{INPUT2B_SCHEMA}でない", kind="schema")
    try:
        when = J.utc_time(man.get("copy_open_time_utc"), "copy_open_time_utc")
    except J.JudgeError:
        return dict(out, reason="manifest2b.jsonのcopy_open_time_utcが読めない", kind="time_unreadable")
    if not when > J.T_STAR:
        return dict(out, reason="copy-openの時刻がt*以前", kind="early")
    if man.get("snapshot_manifest_sha256") != J.sha256_file(snap / "manifest.json"):
        return dict(out, reason="snapshot_manifest_sha256が写しのmanifest.jsonのSHA-256と違う", kind="snapshot_sha")
    files, missing, sacct = man.get("files"), man.get("missing"), man.get("sacct")
    hexes = re.compile(r"[0-9a-f]{64}")
    form = (isinstance(files, list) and isinstance(missing, list) and isinstance(sacct, dict)
            and all(isinstance(f, dict) and isinstance(f.get("run_id"), str)
                    and L.RUN_ID_COPY.fullmatch(f["run_id"]) is not None and f.get("name") in COPY_NAMES
                    and f.get("copy") == f"input2b/runs/{f['run_id']}/{f['name']}"
                    and isinstance(f.get("sha256"), str) and hexes.fullmatch(f["sha256"]) is not None
                    and isinstance(f.get("source_changed"), bool) for f in files)
            and all(isinstance(m, dict) and isinstance(m.get("run_id"), str) and m.get("name") in COPY_NAMES
                    for m in missing)
            and (sacct.get("copy") is None
                 or (isinstance(sacct["copy"], str) and isinstance(sacct.get("sha256"), str))))
    if not form or len({(f["run_id"], f["name"]) for f in files}) != len(files):
        return dict(out, reason="manifest2b.jsonの形が違う", kind="form")
    listed = {"input2b/manifest2b.json": None}
    listed.update({f["copy"]: f["sha256"] for f in files})
    if sacct["copy"] is not None:
        listed[sacct["copy"]] = sacct["sha256"]
    inside = d.resolve()
    for rel, want in listed.items():
        path = (snap / rel).resolve()
        if inside not in path.parents or not path.is_file() or (want is not None and J.sha256_file(path) != want):
            return dict(out, reason=f"載っているファイル{rel}がない、またはSHA-256が違う", kind="listed_file")
    extra = sorted(p.relative_to(snap).as_posix() for p in d.rglob("*")
                   if p.is_file() and p.relative_to(snap).as_posix() not in listed)
    if extra:
        return dict(out, reason=f"manifest2b.jsonに載っていないファイルがある：{extra}", kind="unlisted_file")
    return dict(out, used=True, kind="used", files={(f["run_id"], f["name"]): f for f in files},
                missing=sorted((m["run_id"], m["name"]) for m in missing),
                changed={f["run_id"] for f in files if f["source_changed"]})


def read_jsonl(path):
    """The objects of a JSON Lines file of input2b/, or None if it cannot be read."""
    try:
        lines = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return None
    return lines if all(isinstance(x, dict) for x in lines) else None


# ----------------------------------------------------------------------------- b* (secs. 4, 6)

def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def bstar_form(data):
    """Reading 19: the fields of 11-3d's JSON that Q1 reads, each there and of its type (sec. 6: each level's
    points_digest, draws.noise_sha256 and, where rho_obs's point_bstar says the point is a value,
    point.bstar_tokens_smaller_coordinate; rho_obs's point_bstar and interval; secs. 10 (e), 13: each level's batches).
    ValueError, KeyError or TypeError otherwise; a level listed twice cannot be read either."""
    levels, rho = {}, {}
    for key, into in (("levels", levels), ("rho_obs", rho)):
        for x in data[key]:
            if x["level"] in into:
                raise ValueError(f"{key} has level {x['level']} twice")
            into[x["level"]] = x
    out = {}
    for level in J.LEVELS:
        x = levels[level]
        point = x.get("point")
        tokens = point.get("bstar_tokens_smaller_coordinate") if isinstance(point, dict) else None
        if tokens is not None and not is_number(tokens):
            raise ValueError(f"level {level}: b* {tokens!r} is not a number")
        batches = [(b["batch_tokens"], b["kstar_kind"], b["kstar_used"]) for b in x["batches"]]
        if any(not L.is_int(b) or not isinstance(kind, str) or not (k is None or is_number(k))
               for b, kind, k in batches):
            raise ValueError(f"level {level}: the batches")
        if not isinstance(x["points_digest"], str) or not isinstance(x["draws"]["noise_sha256"], str):
            raise ValueError(f"level {level}: the digest or noise_sha256")
        out[level] = dict(tokens=tokens, digest=x["points_digest"], noise_sha256=x["draws"]["noise_sha256"],
                          batches=batches)
    rho_out = {}
    for level in MAIN_LEVELS_Q:
        st, iv = rho[level]["point_bstar"], rho[level]["interval"]
        if not isinstance(st, list) or len(st) != 2 or any(s not in BS.STATUS for s in st):
            raise ValueError(f"rho_obs {level}: the point_bstar {st!r}")
        if not isinstance(iv, dict):
            raise ValueError(f"rho_obs {level}: the interval")
        for lv, s in ((level, st[0]), (J.BASE_LEVEL, st[1])):
            if s in OK_STATUS and out[lv]["tokens"] is None:
                raise ValueError(f"level {lv}: no bstar_tokens_smaller_coordinate, though rho_obs {level}'s "
                                 f"point_bstar is {s}")
        rho_out[level] = dict(point_bstar=st, interval=iv)
    return out, rho_out


MAIN_LEVELS_Q = L.MAIN_LEVELS


def json_versions(raw):
    """The b* JSON's versions (11-3d's writer: python, numpy, machine), text only; None without them."""
    try:
        v = json.loads(raw).get("versions")
    except (ValueError, AttributeError):
        return None
    return v if isinstance(v, dict) and all(isinstance(x, str) for x in v.values()) else None


def read_bstar(json_path, json_sha, npz_path, npz_sha, s2_sha):
    """Secs. 4, 6 and H16: b*'s JSON and npz and their checks. A failed check is no stop: json_ok/npz_ok and the
    reason tell which values cannot be computed."""
    out = dict(json_path=str(json_path), json_sha256=None, json_ok=False, json_reason=None, json_versions=None,
               npz_path=str(npz_path), npz_sha256=None, npz_ok=False, npz_reason=None, npz_numpy_version=None,
               levels=None, rho=None, draws=None, json_kind=None, npz_kind=None)
    skip = "b*のJSONの照らしに外れたので照らさない"
    try:
        raw = Path(json_path).read_bytes()
    except OSError as e:
        return dict(out, json_reason=f"b*のJSONがない、または読めない（{type(e).__name__}）", npz_reason=skip,
                    json_kind="missing", npz_kind="not_checked")
    out["json_sha256"] = sha_bytes(raw)
    out["json_versions"] = json_versions(raw)  # read before the checks: it tells why one fails
    if out["json_sha256"] != json_sha:
        return dict(out, json_reason=f"b*のJSONのSHA-256が{json_sha[:8]}…でない", npz_reason=skip, json_kind="sha256",
                    npz_kind="not_checked")
    try:
        levels, rho = bstar_form(json.loads(raw))
    except (ValueError, KeyError, TypeError) as e:
        return dict(out, json_reason=f"b*のJSONの形が違う（{type(e).__name__}: {e}）", npz_reason=skip, json_kind="form",
                    npz_kind="not_checked")
    out.update(json_ok=True, levels=levels, rho=rho, json_kind="ok")
    try:
        nraw = Path(npz_path).read_bytes()
    except OSError as e:
        return dict(out, npz_reason=f"npzがない、または読めない（{type(e).__name__}）", npz_kind="missing")
    out["npz_sha256"] = sha_bytes(nraw)
    try:
        with np.load(io.BytesIO(nraw), allow_pickle=False) as z:
            arrays, error = {name: z[name] for name in z.files}, None
    except Exception as e:  # noqa: BLE001 - a bad zip or array is a failed check, not a stop (sec. 4)
        arrays, error = {}, e

    def text(name):
        a = arrays.get(name)
        return str(a) if isinstance(a, np.ndarray) and a.shape == () and a.dtype.kind == "U" else None

    out["npz_numpy_version"] = text("numpy_version")  # as the JSON's versions: read before the checks
    if out["npz_sha256"] != npz_sha:
        return dict(out, npz_reason=f"npzのSHA-256が{npz_sha[:8]}…でない", npz_kind="sha256")
    if error is not None:
        return dict(out, npz_reason=f"npzが読めない（{type(error).__name__}）", npz_kind="unreadable")
    if text("schema") != BS.SCHEMA:
        return dict(out, npz_reason=f"npzのschemaが{BS.SCHEMA}でない", npz_kind="schema")
    if text("plan_sha256") != s2_sha:
        return dict(out, npz_reason="npzのplan_sha256が段階2の計画のJSONのSHA-256でない", npz_kind="plan_sha256")
    draws = {}
    for level in J.LEVELS:
        if text(f"mu{level}_points_digest") != levels[level]["digest"]:
            return dict(out, npz_reason=f"npzのmu{level}_points_digestがJSONのpoints_digestでない",
                        npz_kind="points_digest")
        if text(f"mu{level}_noise_sha256") != levels[level]["noise_sha256"]:
            return dict(out, npz_reason=f"npzのmu{level}_noise_sha256がJSONのnoise_sha256でない", npz_kind="noise_sha256")
        a = arrays.get(f"mu{level}_bstar")
        if not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype.kind != "f" or not len(a):
            return dict(out, npz_reason=f"npzのmu{level}_bstarが引きの列でない", npz_kind="draws")
        draws[level] = a.astype(float)
    if len({len(a) for a in draws.values()}) != 1:
        return dict(out, npz_reason="npzの水準の引きの数が違う", npz_kind="draws")
    for level in MAIN_LEVELS_Q:
        with np.errstate(invalid="ignore"):  # 11-3d's nan of 0 x inf is null in its JSON too
            iv = BS.interval(BS.ratio(draws[level], draws[J.BASE_LEVEL]))
        if dict(iv, lo=BS.jnum(iv["lo"]), hi=BS.jnum(iv["hi"])) != rho[level]["interval"]:
            return dict(out, npz_reason=f"npzの引きから作り直したρ_obs({level})の区間がJSONの区間と違う",
                        npz_kind="rho_interval")
    return dict(out, npz_ok=True, draws=draws, npz_kind="ok")


# ----------------------------------------------------------------------------- the steps of a run (sec. 8.0)

def rows_from_dn(dn, train_steps, T):
    """Sec. 8.0: the steps (step, read, B_actual) from the ledger's dn, and the names of the checks that fail (then no
    rows)."""
    keys = ("B", "first_step", "last_step", "n_steps")
    if not isinstance(dn, list) or not dn or any(
            not isinstance(d, dict) or not all(L.is_int(d.get(k)) for k in keys) or d["B"] <= 0 or d["n_steps"] <= 0
            for d in dn):
        return None, ["dn_form"]
    bad = []
    if dn[0]["first_step"] != 0:
        bad.append("dn_first_step_not_0")
    if any(b["first_step"] != a["last_step"] + 1 for a, b in zip(dn, dn[1:])):
        bad.append("dn_not_contiguous")
    if any(d["n_steps"] != d["last_step"] - d["first_step"] + 1 for d in dn):
        bad.append("dn_n_steps_not_span")
    if sum(d["n_steps"] for d in dn) != train_steps:
        bad.append("dn_steps_not_train_steps")
    if sum(d["n_steps"] * d["B"] for d in dn) != T:
        bad.append("dn_tokens_not_T")
    if bad:
        return None, bad
    rows, read = [], 0
    for d in dn:
        for _ in range(d["n_steps"]):
            rows.append(dict(step=len(rows), read=read, B_actual=d["B"]))
            read += d["B"]
    return rows, []


def rows_from_steps_file(lines, train_steps, T):
    """Sec. 8.0 for a run without dn: the steps of input2b's s3_steps.jsonl, with the same checks."""
    if lines is None or not lines or any(not all(L.is_int(x.get(k)) for k in ("step", "read", "B_actual"))
                                         or x["B_actual"] <= 0 for x in lines):
        return None, ["steps_file_form"]
    rows = [dict(step=x["step"], read=x["read"], B_actual=x["B_actual"]) for x in lines]
    bad = []
    if [r["step"] for r in rows] != list(range(len(rows))):
        bad.append("steps_file_not_consecutive")
    if rows[0]["read"] != 0 or any(b["read"] != a["read"] + a["B_actual"] for a, b in zip(rows, rows[1:])):
        bad.append("steps_file_read_not_cumulative")
    if len(rows) != train_steps:
        bad.append("steps_file_steps_not_train_steps")
    if sum(r["B_actual"] for r in rows) != T:
        bad.append("steps_file_tokens_not_T")
    return (None, bad) if bad else (rows, [])


def triples(rows):
    return [(r["step"], r["read"], r["B_actual"]) for r in rows]


def step_lists(runs, recs, inp, snap):
    """Sec. 8.0 and reading 3 (c)-(e) for the runs of describe: {run_id: dict(rows, problems, marks, files)} and the
    reason input2b/ as a whole is not used, if it is not. files: the run's usable input2b files {name: path}."""
    info = {}
    for r in runs:
        rec = recs[r["run_id"]]
        of = rec.get("open_fields") or {}
        s3s, summ = of.get("s3_summary.json") or {}, of.get("summary.json") or {}
        x = dict(T=r["T"], train_steps=summ.get("train_steps"), rows=None, problems=[], marks=[], files={},
                 n_probes_ledger=s3s.get("n_probes"), dn=s3s.get("dn"))
        if x["dn"] is not None:
            x["rows"], x["problems"] = rows_from_dn(x["dn"], x["train_steps"], r["T"])
        if inp["used"]:
            if r["run_id"] in inp["changed"]:
                x["marks"].append("input2b_source_changed")
            else:
                x["files"] = {name: snap / f["copy"] for (rid, name), f in inp["files"].items() if rid == r["run_id"]}
        info[r["run_id"]] = x
    differ = []
    for rid, x in info.items():
        if x["rows"] is not None and "s3_steps.jsonl" in x["files"]:
            lines = read_jsonl(x["files"]["s3_steps.jsonl"])
            if lines is None or [(y.get("step"), y.get("read"), y.get("B_actual")) for y in lines] != triples(
                    x["rows"]):
                differ.append(rid)
    whole = None
    if len(differ) >= 2:
        whole = f"s3_steps.jsonlが2つ以上のrunでdnの列と違う（{len(differ)}本）：写しの取り違えとみる"
    for rid, x in info.items():
        if whole is not None:
            x["files"] = {}
        elif rid in differ:
            x["files"] = {}
            x["marks"].append("input2b_steps_differ")
        if x["dn"] is None:
            if "s3_steps.jsonl" in x["files"]:
                x["rows"], x["problems"] = rows_from_steps_file(read_jsonl(x["files"]["s3_steps.jsonl"]),
                                                                x["train_steps"], x["T"])
                x["marks"].append("steps_from_input2b")
            else:
                x["problems"] = ["no_dn"]
    return info, whole


def window_of(x):
    """W of sec. 6 (Fraction): calib's window_value on the run's steps and its T (T1 for the first-budget runs of q),
    or the names of the checks that fail."""
    if x["rows"] is None:
        return None, x["problems"]
    try:
        return CAL.window_value(x["rows"], x["T"]), []
    except ValueError:  # reading 2: no step in the window
        return None, ["no_step_in_window"]


# ----------------------------------------------------------------------------- times (secs. 3, 8.1)

def t_of(B):
    """Sec. 3: (t(B) in seconds, extrapolated): the table, linear in B between the two measured neighbours, below 1/4x
    the line in (ln B, ln t) through 1/4x and 1/2x. ValueError outside."""
    tb = sorted(T_TABLE)
    if not L.is_int(B) or not 0 < B <= tb[-1]:
        raise ValueError(f"B {B!r} is outside the time table")
    if B in T_TABLE:
        return T_TABLE[B], False
    if B < tb[0]:
        b0, b1 = tb[0], tb[1]
        slope = (math.log(T_TABLE[b1]) - math.log(T_TABLE[b0])) / (math.log(b1) - math.log(b0))
        return math.exp(math.log(T_TABLE[b0]) + slope * (math.log(B) - math.log(b0))), True
    lo, hi = max(b for b in tb if b < B), min(b for b in tb if b > B)
    return T_TABLE[lo] + (B - lo) * (T_TABLE[hi] - T_TABLE[lo]) / (hi - lo), False


def c_of(B):
    """Sec. 3: c(B) of the table, linear in B between the measured neighbours, only within 1/4x..4x."""
    cb = sorted(C_TABLE)
    if not L.is_int(B) or not cb[0] <= B <= cb[-1]:
        raise ValueError(f"B {B!r} is outside c's table")
    if B in C_TABLE:
        return C_TABLE[B]
    lo, hi = max(b for b in cb if b < B), min(b for b in cb if b > B)
    return C_TABLE[lo] + (B - lo) * (C_TABLE[hi] - C_TABLE[lo]) / (hi - lo)


def probe_points(rows, T):
    """Sec. 3: the k-th probe runs before the first step whose read (before its update) is at least k x 131,072,000
    and below T; B_probe is the B_actual of the step before it. [(step, B_probe)]"""
    out, k = [], 1
    for i, r in enumerate(rows):
        if k * S3.I_PROBE <= r["read"] < T:
            out.append((r["step"], rows[i - 1]["B_actual"]))
            k += 1
    return out


STEPS_PROBLEMS = (("dn_", "ledgerのdnが合わない"),
                  ("steps_file_", "dnのないrunのinput2b/のs3_steps.jsonlが合わない"),
                  ("no_dn", "ledgerにdnがなく、input2b/のs3_steps.jsonlも使えない"))


def steps_reason(problems):
    """The reason a run has no steps, by the kind of its problems (their names stay the marks)."""
    groups = {}
    for p in problems:
        text = next((t for prefix, t in STEPS_PROBLEMS if p.startswith(prefix)), "stepの列が作れない")
        groups.setdefault(text, []).append(p)
    return "；".join(f"{t}：" + "、".join(ps) for t, ps in groups.items())


def run_time(role, x):
    """Sec. 8.1 of one run: T_run = sum t(B_k) + sum c(B_probe) (the roles with a probe), its parts and marks."""
    out = dict(T_run_s=None, train_s=None, probe_s=None, probe_share=None, n_probes_rule=None,
               n_probes_ledger=x["n_probes_ledger"], extrapolated_step_s=None, marks=list(x["marks"]), outcome=None,
               reason=None, probe_steps=None)
    rows = x["rows"]
    if rows is None:
        return dict(out, outcome=NOT_REC, reason=steps_reason(x["problems"]), marks=out["marks"] + x["problems"])
    try:
        secs = []
        for i, r in enumerate(rows):
            t, extra = t_of(r["B_actual"])
            if extra and i != len(rows) - 1:
                raise ValueError(f"step {r['step']} has B {r['B_actual']} below 1/4x and is not the last")
            if extra:
                out["extrapolated_step_s"] = t
                out["marks"].append("extrapolated_last_step")
            secs.append(t)
        probes = probe_points(rows, x["T"]) if role in L.PROBE_ROLES else []
        cs = [c_of(b) for _, b in probes]
    except ValueError as e:
        return dict(out, outcome=NOT_REC, reason=f"記録の不整合：{e}", marks=out["marks"] + ["B_outside_table"])
    train, probe = math.fsum(secs), math.fsum(cs)
    out.update(T_run_s=train + probe, train_s=train, probe_s=probe, probe_share=probe / (train + probe),
               n_probes_rule=len(probes), probe_steps=[s for s, _ in probes], outcome=OUT)
    # every role, simple too: a simple run with a probe is a wrong setting, and T_run leaves the probe's seconds out
    if x["n_probes_ledger"] is None:
        out["marks"].append("n_probes_ledger_missing")
    elif not L.is_int(x["n_probes_ledger"]) or x["n_probes_ledger"] != len(probes):
        out["marks"].append("n_probes_differ")
    if "cbs_events.jsonl" in x["files"]:
        ev = read_jsonl(x["files"]["cbs_events.jsonl"])
        if ev is None:
            out["marks"].append("cbs_events_unreadable")
        elif [e.get("step") for e in ev if e.get("kind") == "probe_step"] != out["probe_steps"]:
            out["marks"].append("probe_steps_differ")
    return out


def ln_interval(draws):
    """Reading 1: J.interval on ln values, the ends back with exp."""
    iv = J.interval(draws)
    return dict(ln_lo=iv["lo"], ln_hi=iv["hi"], lo_s=None if iv["lo"] is None else math.exp(iv["lo"]),
                hi_s=None if iv["hi"] is None else math.exp(iv["hi"]), n_undetermined=iv["n_undetermined"])


def fixed_times(res, level, ctx, lnk):
    """Sec. 8.1: T_fix = K* t(B) of each point of the curve (reading 1: ln T_fix = the column of fixed_lnk + ln t(B)),
    and the fastest point (the minimum of each draw; a draw with a nan is undetermined)."""
    fixed, cols = {}, []
    for j, b in enumerate(ctx["batches"]):
        unit = f"fixed_mu{level}_B{b}"
        row = res["fixed"][unit]
        cls = ctx["cls"][b]
        if cls != "curve":
            fixed[unit] = dict(batch=b, **{"class": cls}, K_star=None, t_s=None, T_fix_s=None, ln_T_fix=None,
                               interval=None, outcome="計算できない（K*が点の値で出ない）", reason=CLASS_TEXT[cls])
            continue
        lt = math.log(t_of(b)[0])
        point, draws = row["ln_kstar"] + lt, lnk[:, j] + lt
        fixed[unit] = dict(batch=b, **{"class": cls}, K_star=math.exp(row["ln_kstar"]), t_s=t_of(b)[0],
                           T_fix_s=math.exp(point), ln_T_fix=point, interval=ln_interval(draws), outcome=OUT,
                           reason=None)
        cols.append((b, point, draws))
    if not cols:
        fast = dict(batch_point=None, T_s=None, ln_T=None, interval=None, outcome="計算できない（曲線の点がない）",
                    reason="曲線の点がない")
    else:
        b, point, _ = min(cols, key=lambda c: (c[1], c[0]))
        draws = np.stack([c[2] for c in cols], axis=1).min(axis=1)
        fast = dict(batch_point=b, T_s=math.exp(point), ln_T=point, interval=ln_interval(draws), outcome=OUT,
                    reason=None)
    return fixed, fast


def config_draws(res, row):
    """Sec. 5: (kind, ln T* draws, ln steps* draws) of a configuration of case a: 2a's main draws, its 0.0013-only
    draws (no sigma-hat), or, when 2a made none, the same functions' draws made here."""
    unit, dr = row["unit"], res["_draws"]
    if row["case"] != "a":
        return None, None, None
    if f"lnT_{unit}" in dr:
        return "main", dr[f"lnT_{unit}"], dr[f"lnS_{unit}"]
    if f"lnT_0013_{unit}" in dr:
        return "0013", dr[f"lnT_0013_{unit}"], dr[f"lnS_0013_{unit}"]
    sig = res["sigma"]
    if sig["sigma_hat"] is not None:
        _, _, lnT, lnS = J.adapt_draws(row, sig["sigma_a"], sig["sigma_hat_steps"])
        return "main_made_by_2b", lnT, lnS
    _, lnT, lnS = J.adapt_draws_0013(row)
    return "0013_made_by_2b", lnT, lnS


def draws_marks(kind):
    return [DRAWS_0013] if kind in ("0013", "0013_made_by_2b") else []


def not_case_a(row):
    """The reason a configuration has no T* (sec. 5's last item)."""
    why = f"2aで場合({row['case']})" + (f"、{row['why']}" if row.get("why") else "")
    return f"計算できない（{why}）"


def config_time(row, kind, lnT, times):
    """Sec. 8.1: the time to reach (ys_time = ln T_run of the runs in T order, J.steps_at at ln T* and each draw, no
    epsilon) and the estimate's cost."""
    out = dict(outcome=None, reason=None, case=row["case"], draws=kind, extrapolated=None, ln_T_time=None,
               T_time_s=None, interval=None, cost_s=None, cost_share=None, cost_reason=None, marks=draws_marks(kind))
    if row["case"] != "a":
        return dict(out, outcome=not_case_a(row), reason=f"場合{row['case']}")
    by_t = sorted(row["pts"], key=lambda r: r["T"])
    out["extrapolated"] = row["extrapolated"]
    bad = [r["run_id"] for r in by_t if times[r["run_id"]]["T_run_s"] is None]
    if bad:  # reading 17
        return dict(out, outcome="計算できない（T_runが出ないrunがある）", reason=f"T_runが出ないrun：{bad}")
    xs = row["xs"]
    ys = [math.log(times[r["run_id"]]["T_run_s"]) for r in by_t]
    point = float(J.steps_at(xs, ys, row["ln_T_star"]))
    out.update(outcome=OUT, ln_T_time=point, T_time_s=math.exp(point),
               interval=ln_interval(J.steps_at(xs, ys, lnT)))
    if row["role"] not in L.PROBE_ROLES:
        out.update(cost_s=0.0, cost_share=0.0)
        return out
    costs = [times[r["run_id"]]["probe_s"] for r in by_t]
    if any(c == 0 for c in costs):  # reading 14: no ln of 0
        out["marks"] = out["marks"] + ["run_without_probe"]
        out["cost_reason"] = "計算できない（Σcが0のrun〔probeが1回もない〕がある：ln 0をとらない）"
        return out
    lc = float(J.steps_at(xs, np.log(costs), row["ln_T_star"]))
    out.update(cost_s=math.exp(lc), cost_share=math.exp(lc) / out["T_time_s"])
    return out


def naganuma(row, kind, lnS, ctx, res):
    """Sec. 7: N = steps* / K*(1/4x) of the level's Anvil curve; ln N of each draw pair, J.interval, exp back."""
    out = dict(outcome=None, reason=None, N=None, one_minus_N=None, ln_N=None, interval=None, draws=kind,
               marks=draws_marks(kind))
    if row["case"] != "a":
        return dict(out, outcome=not_case_a(row), reason=f"場合{row['case']}")
    if ctx["cls"].get(QUARTER) != "curve":
        return dict(out, outcome="計算できない（1/4×のK*が点の値で出ない）", reason="1/4×が曲線の点でない")
    j = ctx["batches"].index(QUARTER)
    point = row["ln_steps_star"] - res["fixed"][f"fixed_mu{row['level']}_B{QUARTER}"]["ln_kstar"]
    iv = J.interval(lnS - res["_draws"][f"fixed_lnk_{row['level']}"][:, j])
    return dict(out, outcome=OUT, ln_N=point, N=math.exp(point), one_minus_N=1 - math.exp(point),
                interval=dict(ln_lo=iv["lo"], ln_hi=iv["hi"], lo=None if iv["lo"] is None else math.exp(iv["lo"]),
                              hi=None if iv["hi"] is None else math.exp(iv["hi"]), n_undetermined=iv["n_undetermined"]))


# ----------------------------------------------------------------------------- q (sec. 6)

def q_interval(values):
    """Sec. 6: BS.interval (no interval if undetermined x 40 > n, else quantile_ext) with the guard: an end that
    quantile_ext gives as nan (0 x inf at an integer position below +inf) is the order statistic there, marked."""
    with np.errstate(invalid="ignore"):  # quantile_ext's 0 x inf, guarded below
        iv = BS.interval(values)
    if iv["status"] != "ok":
        return dict(lo=None, hi=None, n_undetermined=iv["n_undetermined"]), []
    v = np.sort(values[~np.isnan(values)])
    ends, marks = {}, []
    for name, q in (("lo", 2.5), ("hi", 97.5)):
        x = iv[name]
        if math.isnan(x):
            x = float(v[int(math.floor((len(v) - 1) * q / 100.0))])
            marks.append(f"quantile_ext_guard_{name}")
        ends[name] = x
    return dict(lo=ends["lo"], hi=ends["hi"], n_undetermined=iv["n_undetermined"]), marks


def unit_reason(res, role, level):
    """Boundary 6: 発散 if a run of the first-budget label ended diverged by t*, else 2a's reason_of (sec. 11)."""
    unit = f"{role}_mu{level}"
    if any(r["label"] == first_label(role, level) and r["why"] == J.DIVERGED for r in res["runs"]):
        return dict(unit=unit, reason=J.DIVERGED, line=None, kind=None, time_utc=None, detail=None)
    return J.reason_of(res["last_lines"], unit)


def q_word(role, level, bound, iv):
    f = F_BAND[level]
    if role == "adapt_up":
        if bound:
            return Q_BOUND
        if iv["lo"] is None:
            return Q_NO_IV
        if 1 / f <= iv["lo"] and iv["hi"] <= f:
            return J.SUPPORT
        return J.NEGATE if iv["hi"] < 1 / f or iv["lo"] > f else J.UNDECIDED
    if bound:
        return S1_BOUND
    if iv["lo"] is None:
        return S1_NO_IV
    if 1 / f <= iv["lo"] and iv["hi"] <= f:
        return S1_IN
    return S1_OUT if iv["hi"] < 1 / f or iv["lo"] > f else S1_ACROSS


def q_part(res, info, bstar):
    """Sec. 6: q of each (level, estimator) in the order boundary 6, record, b*'s inputs, word; the reference rows; the
    count of the sub-conclusion."""
    counted = {r["label"]: r for r in res["runs"] if r["counted"]}
    out = {}
    for level in MAIN_LEVELS_Q:
        for est, role in ESTIMATOR_ROLES:
            q = dict(role=role, run_id=None, base_run_id=None, outcome=None, word=None, reason=None, reasons=[],
                     W=None, W_base=None, W_float=None, W_base_float=None, W_ratio=None, rho_point=None, R_point=None,
                     bstar_point_status=None, band_f=F_BAND[level], interval=None, marks=[], w_spread_interval=None)
            out[f"{level}_{est}"] = q
            ra, rb = counted.get(first_label(role, level)), counted.get(first_label(role, J.BASE_LEVEL))
            if ra is None or rb is None:
                q["reasons"] = [unit_reason(res, role, lv) for lv, r in ((level, ra), (J.BASE_LEVEL, rb)) if r is None]
                q.update(outcome=CANNOT, reason=J.combined([x["reason"] for x in q["reasons"]]))
                continue
            q.update(run_id=ra["run_id"], base_run_id=rb["run_id"])
            wa, pa = window_of(info[ra["run_id"]])
            wb, pb = window_of(info[rb["run_id"]])
            q.update(W=wa, W_base=wb, W_float=None if wa is None else float(wa),
                     W_base_float=None if wb is None else float(wb))
            if pa or pb:
                q["marks"] = [f"{rid}: {p}" for rid, ps in ((ra["run_id"], pa), (rb["run_id"], pb)) for p in ps]
                q.update(outcome=NOT_REC, reason="窓Wの値が出ないrunがある（8.0の照らし）")
                continue
            q["W_ratio"] = wr = float(wa / wb)
            if not bstar["json_ok"]:
                q.update(outcome=NOT_BSTAR, reason=bstar["json_reason"])
                continue
            st = bstar["rho"][level]["point_bstar"]
            bound = any(s in BOUND_STATUS for s in st)
            q["bstar_point_status"] = st
            if not bound:
                q["rho_point"] = rho = float(BS.ratio(bstar["levels"][level]["tokens"],
                                                      bstar["levels"][J.BASE_LEVEL]["tokens"]))
                q["R_point"] = float(BS.ratio(wr, rho))
            if not bstar["npz_ok"]:
                q.update(outcome=NOT_BSTAR, reason=bstar["npz_reason"])
                continue
            rho_k = BS.ratio(bstar["draws"][level], bstar["draws"][J.BASE_LEVEL])
            q["interval"], marks = q_interval(BS.ratio(wr, rho_k))
            q["marks"] += marks
            q.update(outcome=OUT, word=q_word(role, level, bound, q["interval"]))
        ref = dict(outcome=None, word=None, reason=None, R_point=None, rho_point=None, bstar_point_status=None,
                   interval=None, marks=[])
        out[f"{level}_reference"] = ref
        if not bstar["json_ok"]:
            ref.update(outcome=NOT_BSTAR, reason=bstar["json_reason"])
            continue
        st = bstar["rho"][level]["point_bstar"]
        ref["bstar_point_status"] = st
        if any(s in BOUND_STATUS for s in st):
            ref["marks"].append("bstar_point_bound_or_undetermined")
        else:
            ref["rho_point"] = rho = float(BS.ratio(bstar["levels"][level]["tokens"],
                                                    bstar["levels"][J.BASE_LEVEL]["tokens"]))
            ref["R_point"] = float(BS.ratio(1.0, rho))
        if not bstar["npz_ok"]:
            ref.update(outcome=NOT_BSTAR, reason=bstar["npz_reason"])
            continue
        rho_k = BS.ratio(bstar["draws"][level], bstar["draws"][J.BASE_LEVEL])
        ref["interval"], marks = q_interval(BS.ratio(1.0, rho_k))
        ref["marks"] += marks
        ref["outcome"] = OUT
    mains = [out[f"{lv}_muonh_up"] for lv in MAIN_LEVELS_Q]
    words = [q["word"] for q in mains if q["outcome"] == OUT]
    counts = {J.SUPPORT: words.count(J.SUPPORT), J.NEGATE: words.count(J.NEGATE),
              J.UNDECIDED: sum(w.startswith(J.UNDECIDED) for w in words),
              CANNOT: sum(q["outcome"] == CANNOT for q in mains), NOT_REC: sum(q["outcome"] == NOT_REC for q in mains),
              NOT_BSTAR: sum(q["outcome"] == NOT_BSTAR for q in mains)}
    conclusion = dict(text=Q_YES if counts[J.SUPPORT] == len(mains) else None, counts=counts)
    return out, conclusion


# ----------------------------------------------------------------------------- figure F4's data (sec. 13)

def grid_of(b):
    """The grid number of a batch of 131,072 x 2^n tokens (n may be negative: stage 2's 1/8x)."""
    if not L.is_int(b) or b <= 0 or b & (b - 1):
        raise ValueError(f"batch {b!r} is not a power of 2")
    return (b.bit_length() - 1 - (QUARTER.bit_length() - 1)) * J.GRID


def curve_line(curve):
    """(tokens, steps) along a curve: A + C / b, or the line where A <= 0, at every F4_STEP-th grid number and its
    points."""
    idx = sorted(set(range(curve.idx[0], curve.idx[-1] + 1, F4_STEP)) | set(curve.idx))
    return [(math.exp(J.lnb(i) + curve.ln_k(i)), math.exp(curve.ln_k(i))) for i in idx]


def f4_rows(level, res, ctx, configs, bstar):
    """Every row figures needs for F4 of one level (sec. 13), as dicts of F4_COLUMNS."""
    rows = []

    def add(kind, **kw):
        rows.append(dict({c: None for c in F4_COLUMNS}, kind=kind, level=level, **kw))

    nodes = [(ctx["idx"][b], b, res["fixed"][f"fixed_mu{level}_B{b}"]["ln_kstar"]) for b in ctx["batches"]
             if ctx["cls"][b] == "curve"]
    kept = {n[1] for n in J.undominated(nodes)}
    for b in ctx["batches"]:
        row = res["fixed"][f"fixed_mu{level}_B{b}"]
        unit = row["unit"]
        if ctx["cls"][b] != "curve":
            add("anvil_not_a_point", label=unit, batch=b, note=f"K*が点の値で出ない：{CLASS_TEXT[ctx['cls'][b]]}"
                + ("" if row.get("reason") is None else f"（{row['reason']['reason']}）"))
            continue
        k = math.exp(row["ln_kstar"])
        add("anvil_point", label=unit, batch=b, x_tokens=b * k, y_steps=k, open=int(b not in kept))
        lo, hi = row["decide"]["fieller"]  # identified: the Fieller interval is bounded (track3_sweep_plan)
        add("anvil_fieller", label=unit, batch=b, x_lo=b * lo, y_lo=lo, x_hi=b * hi, y_hi=hi)
    curve = J.curve_of(ctx, ctx["point"])
    if isinstance(curve, J.Curve):
        for x, y in curve_line(curve):
            add("anvil_curve", x_tokens=x, y_steps=y)
    else:
        add("anvil_curve_none", note="曲線の点が2つ未満（負ける点を除いた後）で、線を描かない")
    if not bstar["json_ok"]:
        add("bridges2_none", note=f"Bridges-2の曲線は描かない（b*のJSONの照らしに外れた：{bstar['json_reason']}）")
    else:
        pts = []
        for b, kind, k in bstar["levels"][level]["batches"]:
            if kind == "value" and k is not None and k > 0:
                pts.append((b, k))
        try:
            nodes2 = [(grid_of(b), b, math.log(k)) for b, k in sorted(pts)]
        except ValueError as e:
            nodes2 = None
            add("bridges2_none", note=f"Bridges-2の曲線は描かない（{e}）")
        if nodes2 is not None:
            kept2 = {n[1] for n in J.undominated(nodes2)}
            for b, k in sorted(pts):
                add("bridges2_point", batch=b, x_tokens=b * k, y_steps=k, open=int(b not in kept2))
            und = J.undominated(nodes2)
            if len(und) >= 2:
                for x, y in curve_line(J.Curve(und, [], set())):
                    add("bridges2_curve", x_tokens=x, y_steps=y)
            else:
                add("bridges2_curve_none", note="Bridges-2の曲線の点が2つ未満で、線を描かない")
    for role in P.CONFIG_ROLES:
        c = configs[f"{role}_mu{level}"]
        if c["row"]["case"] != "a":
            add("P_not_drawn", label=c["row"]["unit"], note=f"2aで場合({c['row']['case']})なので描かない")
            continue
        it, ist = J.interval(c["lnT"]), J.interval(c["lnS"])
        add("P", label=c["row"]["unit"], x_tokens=math.exp(c["row"]["ln_T_star"]),
            y_steps=math.exp(c["row"]["ln_steps_star"]),
            x_lo=None if it["lo"] is None else math.exp(it["lo"]),
            x_hi=None if it["hi"] is None else math.exp(it["hi"]),
            y_lo=None if ist["lo"] is None else math.exp(ist["lo"]),
            y_hi=None if ist["hi"] is None else math.exp(ist["hi"]),
            marker="0013" if c["kind"] in ("0013", "0013_made_by_2b") else "main", note=c["kind"])
    for text in F4_NOTES + ((F4_NOTE_BASE,) if level == J.BASE_LEVEL else ()):
        add("note", note=text)
    return rows


F4_COLUMNS = ("kind", "level", "label", "batch", "x_tokens", "y_steps", "x_lo", "y_lo", "x_hi", "y_hi", "open",
              "marker", "note")


# ----------------------------------------------------------------------------- the computation of Q1

def compute(res, recs, inp, bstar, snap):
    """Secs. 6, 7, 8.0, 8.1 and 13 (Q1) from run()'s result, the copy's ledgers, input2b/ and b*."""
    runs = sorted((r for r in res["runs"] if r["counted"] and r["role"] in L.COPY_ROLES), key=J.order_key)
    info, whole = step_lists(runs, recs, inp, snap)
    if whole is not None:  # manifest2b.json's list of the missing files stays in the copy
        inp = dict(inp, used=False, reason=whole, missing=[], kind="steps_differ_2plus")
    times = {}
    for r in runs:
        t = run_time(r["role"], info[r["run_id"]])
        times[r["run_id"]] = dict(role=r["role"], level=r["level"], T=r["T"], **t)
    configs, naga, ctime, fixed, fastest, f4 = {}, {}, {}, {}, {}, {}
    for level in J.LEVELS:
        ctx = J.level_context(level, res["fixed"], res["runs"])
        lnk = res["_draws"][f"fixed_lnk_{level}"]
        fx, fast = fixed_times(res, level, ctx, lnk)
        fixed.update(fx)
        fastest[level] = fast
        for role in P.CONFIG_ROLES:
            row = res["configs"][f"{role}_mu{level}"]
            kind, lnT, lnS = config_draws(res, row)
            configs[row["unit"]] = dict(row=row, kind=kind, lnT=lnT, lnS=lnS)
            ctime[row["unit"]] = config_time(row, kind, lnT, times)
            naga[row["unit"]] = naganuma(row, kind, lnS, ctx, res)
        f4[level] = f4_rows(level, res, ctx, configs, bstar)
    q, conclusion = q_part(res, info, bstar)
    steps = {rid: dict(source="dn" if x["dn"] is not None else ("s3_steps.jsonl" if x["rows"] else None),
                       n_steps=None if x["rows"] is None else len(x["rows"]), problems=x["problems"],
                       marks=x["marks"], input2b_files=sorted(x["files"])) for rid, x in info.items()}
    return dict(inp=inp, times=times, configs=configs, ctime=ctime, naga=naga, fixed=fixed, fastest=fastest, f4=f4,
                q=q, q_conclusion=conclusion, steps=steps, runs=runs, info=info)


# ----------------------------------------------------------------------------- Q2: 8.2, the 8-card time

def eight_consts():
    """Sec. 3 and reading 25: delta's ends (the public log's range - t(1x) / 8, t(1x) of the time table) and t8(1x)'s."""
    t1 = T_TABLE[J.B1]
    lo, hi = PUBLIC_8_S[0] - t1 / 8, PUBLIC_8_S[1] - t1 / 8
    return dict(delta_lo_s=lo, delta_hi_s=hi, t8_1x_lo_s=t1 / 8 + lo, t8_1x_hi_s=t1 / 8 + hi,
                public_lo_s=PUBLIC_8_S[0], public_hi_s=PUBLIC_8_S[1], t_1x_s=t1)


def t8_of(B, k):
    """Reading 26: (lower, upper) of one step's 8-card time: t(B)/8 + delta_lo; the upper t(B)/8 + delta_hi from 1x and
    t8(1x)'s upper below 1x (the last step below 1/4x too, its t(B) extrapolated as in 8.1)."""
    t, _ = t_of(B)
    return t / 8 + k["delta_lo_s"], (t / 8 + k["delta_hi_s"] if B >= J.B1 else k["t8_1x_hi_s"])


PARTS8 = ("lo_s", "hi_s", "train_lo_s", "train_hi_s", "probe_lo_s", "probe_hi_s")


def run_time8(role, x, t81, k):
    """Reading 26 of one run: the training part (each step's t8) and the probe part ([c/8, c] at 8.1's probes and
    B_probe; 0 for simple). A run without 8.1's T_run cannot be computed either, for 8.1's reason."""
    out = dict({p: None for p in PARTS8}, outcome=t81["outcome"], reason=t81["reason"])
    if t81["outcome"] != OUT:
        return out
    ends = [t8_of(r["B_actual"], k) for r in x["rows"]]
    cs = [c_of(b) for _, b in probe_points(x["rows"], x["T"])] if role in L.PROBE_ROLES else []
    tl, th = math.fsum(e[0] for e in ends), math.fsum(e[1] for e in ends)
    pl, ph = math.fsum(c / 8 for c in cs), math.fsum(cs)
    return dict(out, lo_s=tl + pl, hi_s=th + ph, train_lo_s=tl, train_hi_s=th, probe_lo_s=pl, probe_hi_s=ph)


def fixed_time8(res, level, ctx, k):
    """Reading 26: each curve point's [K* x t8(B)'s lower, upper] (K* the point value) and the fastest point's [the
    least lower, the least upper] of the curve points, with the batch of each (the smaller batch on a tie)."""
    fixed, pts = {}, []
    for b in ctx["batches"]:
        unit = f"fixed_mu{level}_B{b}"
        if ctx["cls"][b] != "curve":
            fixed[unit] = dict(batch=b, lo_s=None, hi_s=None, outcome="計算できない（K*が点の値で出ない）",
                               reason=CLASS_TEXT[ctx["cls"][b]])
            continue
        kstar = math.exp(res["fixed"][unit]["ln_kstar"])
        lo, hi = t8_of(b, k)
        fixed[unit] = dict(batch=b, lo_s=kstar * lo, hi_s=kstar * hi, outcome=OUT, reason=None)
        pts.append((b, kstar * lo, kstar * hi))
    if not pts:
        return fixed, dict(lo_s=None, hi_s=None, batch_lo=None, batch_hi=None,
                           outcome="計算できない（曲線の点がない）", reason="曲線の点がない")
    lo, hi = min(pts, key=lambda p: (p[1], p[0])), min(pts, key=lambda p: (p[2], p[0]))
    return fixed, dict(lo_s=lo[1], hi_s=hi[2], batch_lo=lo[0], batch_hi=hi[0], outcome=OUT, reason=None)


def config_time8(row, ct, times8):
    """Reading 26: each end and part of the runs' 8-card times, its ln interpolated at the point value's ln T* with
    J.steps_at over 8.1's xs (T order); no interval of draws. Simple's probe part is 0 (no ln); a role with a probe and
    a run without one leaves its probe part out (no ln 0, as reading 14). Without 8.1's time, 8.1's outcome."""
    out = dict({p: None for p in PARTS8}, outcome=ct["outcome"], reason=ct["reason"], marks=[])
    if ct["outcome"] != OUT:
        return out
    by_t = sorted(row["pts"], key=lambda r: r["T"])
    for p in PARTS8:
        vals = [times8[r["run_id"]][p] for r in by_t]
        if p.startswith("probe"):
            if row["role"] not in L.PROBE_ROLES:
                out[p] = 0.0
                continue
            if any(v == 0 for v in vals):
                out["marks"] = ["run_without_probe"]
                continue
        out[p] = math.exp(float(J.steps_at(row["xs"], [math.log(v) for v in vals], row["ln_T_star"])))
    return out


# ----------------------------------------------------------------------------- Q2: the runs' files of input2b/

def file_state(rid, x, name, inp):
    """Readings 28-31: (the path of the run's usable input2b file, None) or (None, the kind of why not)."""
    if not inp["used"]:
        return None, "input2b_absent" if inp.get("kind") == "absent" else "input2b_not_used"
    if "input2b_source_changed" in x["marks"]:
        return None, "source_changed"
    if "input2b_steps_differ" in x["marks"]:
        return None, "steps_differ"
    if name in x["files"]:
        return x["files"][name], None
    return None, "missing" if (rid, name) in inp["missing"] else "not_listed"


def run_files(rid, x, inp):
    """{name: (its lines (the two JSON Lines files) or text (gpu_clock.csv), None) or (None, kind)}: each usable file
    read once; one that cannot be read is 'unreadable'."""
    out = {}
    for name in COPY_NAMES:
        path, kind = file_state(rid, x, name, inp)
        data = None
        if path is not None:
            if name == CLOCK_FILE:
                try:
                    data = Path(path).read_text()
                except (OSError, ValueError):
                    data = None
            else:
                data = read_jsonl(path)
            kind = "unreadable" if data is None else None
        out[name] = (data, kind)
    return out


def none_text(kind):
    return f"{FILE_NONE}（{FILE_KINDS[kind]}）"


def finite(x):
    return is_number(x) and math.isfinite(x)


# ----------------------------------------------------------------------------- Q2: 8.3, the records of each run

LEDGER_8_3 = ("probe_seconds_median", "eval_seconds_total", "n_evals", "start_seconds", "first_step_seconds",
              "n_probes", "n_usable", "n_batch_changes")


def s3_summary(rec):
    return ((rec.get("open_fields") or {}).get("s3_summary.json") or {}) if isinstance(rec, dict) else {}


def run_record(x, rec, files):
    """Reading 28 (8.3) of one run: the clock (the last line's clock_s of its usable s3_steps.jsonl), evaluation and
    start (the ledger's elapsed_s - the clock), the sum of the estimate's seconds (the probe_step lines of its usable
    cbs_events.jsonl), the ledger's fields, and W (sec. 6's window value of its steps and T). A file that cannot be
    used leaves its fields null with ファイルなし（…） in its outcome; the others are given."""
    s3s = s3_summary(rec)
    w, why = window_of(x)
    out = dict(W_float=None if w is None else float(w), W_outcome=OUT if w is not None else NOT_REC,
               W_reason=None if w is not None else "、".join(why), elapsed_s=rec.get("elapsed_s"), steps_file=OUT,
               clock_s=None, eval_and_start_s=None, events_file=OUT, probe_seconds_sum=None,
               n_probe_step_lines=None, **{key: s3s.get(key) for key in LEDGER_8_3})
    lines, kind = files[S3.STEPS_FILE]
    if kind is None and not (lines and finite(lines[-1].get("clock_s"))):
        kind = "unreadable"
    if kind is not None:
        out["steps_file"] = none_text(kind)
    else:
        out["clock_s"] = lines[-1]["clock_s"]
        if finite(out["elapsed_s"]):
            out["eval_and_start_s"] = out["elapsed_s"] - out["clock_s"]
    ev, kind = files[S3.EVENTS_FILE]
    secs = [] if kind is not None else [e.get("seconds") for e in ev if e.get("kind") == "probe_step"]
    if kind is None and not all(finite(s) for s in secs):
        kind = "unreadable"
    if kind is not None:
        out["events_file"] = none_text(kind)
    else:
        out.update(probe_seconds_sum=math.fsum(secs), n_probe_step_lines=len(secs))
    return dict(out, **clock_check(rec, files))


# Fix 1, G2 (reading 46): sbatch starts nvidia-smi right after the ledger's run-start (todo9_s3_anvil.sbatch 384-398),
# so the first sample is seconds after start_epoch; a time zone taken wrong is 1,800 s or more off
CLOCK_FAR_S = 60
CLOCK_SAME_SECOND, CLOCK_FAR = "clock_rows_same_second", "clock_first_sample_far"


def clock_check(rec, files):
    """Fix 1, G2 (reading 46): gpu_clock.csv's two premises made visible for each run whose file is usable: the most
    lines read_clock uses (the skipped ones of readings 30 and 44 out) at one read second (1 is one GPU's lines), and
    the earliest used line's time (epoch seconds, read with start_time's offset) - the ledger's start_epoch; marked
    when the first is 2 or more and when the second is more than CLOCK_FAR_S off either way. Null (no mark) without
    the usable file, the offset (reading 30) or a used line; the second also without start_epoch. No value of the clock
    or power, and not in Q1's marks (reading 36)."""
    out = dict(clock_rows_per_second_max=None, clock_first_sample_offset_s=None, clock_marks=[])
    text, kind = files[CLOCK_FILE]
    off = start_offset(rec)
    samples = [] if kind is not None or text is None or off is None else read_clock(text, off)[0]
    if not samples:
        return out
    per = {}
    for t, _, _ in samples:  # t is already whole seconds (read_clock drops the fraction)
        per[t] = per.get(t, 0) + 1
    out["clock_rows_per_second_max"] = max(per.values())
    if finite(rec.get("start_epoch")):
        out["clock_first_sample_offset_s"] = min(per) - rec["start_epoch"]
    far = out["clock_first_sample_offset_s"] is not None and abs(out["clock_first_sample_offset_s"]) > CLOCK_FAR_S
    out["clock_marks"] = [m for m, on in ((CLOCK_SAME_SECOND, out["clock_rows_per_second_max"] >= 2), (CLOCK_FAR, far))
                          if on]
    return out


def by_unit(runs, recs):
    """Sec. 8.3 (todo9 529 and 540): the number of probes, usable points and batch changes of each unit's runs in T
    order (the ledger's)."""
    out = {}
    for r in sorted(runs, key=lambda r: (r["T"], J.order_key(r))):
        s3s = s3_summary(recs.get(r["run_id"]))
        out.setdefault(r["unit"], []).append(dict(run_id=r["run_id"], T=r["T"], n_probes=s3s.get("n_probes"),
                                                  n_usable=s3s.get("n_usable"),
                                                  n_batch_changes=s3s.get("n_batch_changes")))
    return out


def fixed_record(r, rec):
    """Reading 28: a fixed run's final_train_time_s and elapsed_s (its ledger)."""
    return dict(unit=r["unit"], level=r["level"], batch=r["batch"], K=r["K"],
                final_train_time_s=rec.get("final_train_time_s"), elapsed_s=rec.get("elapsed_s"),
                **{k: r[k] for k in ("invalid", "calibration") if k in r})


# ----------------------------------------------------------------------------- Q2: 8.4, the copy's dn and the clock

def interp_cmp(d):
    """Reading 29: for an interval whose B is not in the time table, the copy's comparison (dn_compare) with t(B) of
    sec. 3 (below 1/4x the extrapolation, marked): rel = median_s / t - 1, flagged when |rel| > DN_REL with at least
    DN_MIN steps kept (the copy's n_kept and median_s). None for a B of the table (the copy's own columns)."""
    B = d.get("B")
    if S3.T_STEP.get(B) is not None:
        return None
    try:
        t, extra = t_of(B)
    except ValueError:
        return dict(t_s=None, extrapolated=None, rel_diff=None, flag=None, outcome="計算できない（Bが時間の表の外）")
    med, kept = d.get("median_s"), d.get("n_kept")
    rel = med / t - 1 if finite(med) else None
    flag = rel is not None and L.is_int(kept) and kept >= S3.DN_MIN and abs(rel) > S3.DN_REL
    return dict(t_s=t, extrapolated=extra, rel_diff=rel, flag=flag, outcome=OUT)


def start_offset(rec):
    """The UTC offset of the run's ledger's start_time (reading 30), or None without one."""
    try:
        return datetime.fromisoformat(rec.get("start_time")).utcoffset()
    except (TypeError, ValueError):
        return None


def offset_text(off):
    m = int(off.total_seconds()) // 60
    return f"{'+' if m >= 0 else '-'}{abs(m) // 60:02d}:{abs(m) % 60:02d}"


def read_clock(text, offset):
    """Reading 30: gpu_clock.csv's samples (epoch seconds, SM clock, power): the first column a time of the run's
    ledger's start_time's UTC offset (fractional seconds dropped, CLOCK_FORMAT; never the machine's time zone), the 2nd
    (clocks.sm) and 4th (power.draw) of 4 or 6 columns. A line whose time cannot be read, or whose 2nd or 4th column is
    not a finite number, is skipped and counted; a blank line is no line."""
    tz = timezone(offset)
    samples, bad_time, bad_num = [], 0, 0
    for line in text.splitlines():
        if not line.strip():
            continue
        f = [x.strip() for x in line.split(",")]
        try:
            t = datetime.strptime(f[0].split(".")[0], CLOCK_FORMAT).replace(tzinfo=tz).timestamp()
        except ValueError:
            bad_time += 1
            continue
        try:
            sm, pw = float(f[1]), float(f[3])
        except (ValueError, IndexError):
            bad_num += 1
            continue
        if not (math.isfinite(sm) and math.isfinite(pw)):
            bad_num += 1
            continue
        samples.append((t, sm, pw))
    return samples, bad_time, bad_num


def run_dn(x, rec, files):
    """Readings 29 and 30 (8.4) of one run: the copy's dn as it is, the column of interpolated t(B) for the B outside
    the table, and the medians of the SM clock and power between the walls of the first and last steps of each
    flagged interval (the copy's flag or the interpolated column's); the other intervals' clock is Q3 (null)."""
    s3s = s3_summary(rec)
    dn = s3s.get("dn")
    out = dict(outcome=OUT, reason=None, dn_flag=s3s.get("dn_flag"), clock_file=None, offset=None,
               n_clock_samples=None, n_skipped_time=None, n_skipped_not_number=None, intervals=[])
    if dn is None:
        return dict(out, outcome="計算できない（ledgerにdnがない）")
    keys = ("B", "first_step", "last_step", "n_steps", "n_kept", "median_s", "t_table_s", "rel_diff", "flag")
    copied = [{k: d.get(k) for k in keys} for d in dn if isinstance(d, dict)] if isinstance(dn, list) else []
    if x["rows"] is None or x["dn"] is None:  # sec. 8.0: the dn does not add up (its record is listed as it is)
        return dict(out, outcome=NOT_REC, reason=steps_reason(x["problems"]),
                    intervals=[dict(d, interp=None, marked=None, clock=None) for d in copied])
    marked = []
    for d in copied:
        it = interp_cmp(d)
        m = d["flag"] is True or (it is not None and it["flag"] is True)
        out["intervals"].append(dict(d, interp=it, marked=m, clock=None))
        if m:
            marked.append(out["intervals"][-1])
    if not marked:
        return out
    lines, skind = files[S3.STEPS_FILE]
    text, ckind = files[CLOCK_FILE]
    off = start_offset(rec)
    out["offset"] = None if off is None else offset_text(off)
    samples = None
    if ckind is not None:
        out["clock_file"] = none_text(ckind)
    elif off is not None:
        samples, bad_time, bad_num = read_clock(text, off)
        out.update(clock_file=OUT, n_clock_samples=len(samples), n_skipped_time=bad_time,
                   n_skipped_not_number=bad_num)
    walls = {} if skind is not None else {y.get("step"): y.get("wall") for y in lines
                                          if L.is_int(y.get("step")) and finite(y.get("wall"))}
    for iv in marked:
        if skind is not None:
            why = none_text(skind)
        elif ckind is not None:
            why = none_text(ckind)
        elif off is None:
            why = "計算できない（ledgerのstart_timeにUTCのoffsetがない）"
        elif walls.get(iv["first_step"]) is None or walls.get(iv["last_step"]) is None:
            why = "計算できない（区間の最初か最後のstepのwallがs3_steps.jsonlにない）"
        else:
            lo, hi = walls[iv["first_step"]], walls[iv["last_step"]]
            inside = [s for s in samples if lo <= s[0] <= hi]
            why = None if inside else "計算できない（標本が0）"
        iv["clock"] = dict(outcome=why or OUT, n_samples=None, sm_clock_median=None, power_median=None)
        if why is None:
            iv["clock"].update(n_samples=len(inside), sm_clock_median=statistics.median(s[1] for s in inside),
                               power_median=statistics.median(s[2] for s in inside))
    return out


def run_excess(role, x, t81, rec, files):
    """Reading 31: the first probe's excess = the seconds of the first probe_step line of the run's usable
    cbs_events.jsonl - c(B_probe1), B_probe1 that of 8.1's first probe; null without a probe. Without the file,
    ファイルなし with the ledger's probe_seconds_first (another definition) beside it as a record."""
    out = dict(excess_s=None, first_probe_seconds=None, c_s=None, B_probe1=None,
               probe_seconds_first=s3_summary(rec).get("probe_seconds_first"), outcome=None, reason=None)  # 39 (iv)
    if t81["outcome"] != OUT:
        return dict(out, outcome=t81["outcome"], reason=t81["reason"])
    probes = probe_points(x["rows"], x["T"]) if role in L.PROBE_ROLES else []
    if not probes:
        return dict(out, outcome=NO_PROBE, reason="単純な増加" if role not in L.PROBE_ROLES else "probeが1回もない")
    out.update(B_probe1=probes[0][1], c_s=c_of(probes[0][1]))
    ev, kind = files[S3.EVENTS_FILE]
    if kind is not None:
        return dict(out, outcome=none_text(kind))
    first = next((e for e in ev if e.get("kind") == "probe_step"), None)
    if first is None:
        return dict(out, outcome="計算できない（cbs_events.jsonlにprobe_stepの行がない）")
    if not finite(first.get("seconds")):
        return dict(out, outcome="計算できない（最初のprobe_stepの行のsecondsが数でない）")
    return dict(out, first_probe_seconds=first["seconds"], excess_s=first["seconds"] - out["c_s"], outcome=OUT)


EXCESS_ROLES = ("adapt_up", "adapt_s1")


def config_excess(row, ct, times, excess):
    """Reading 31: ln(T_run + the excess) of the runs interpolated as 8.1 at the point value's ln T* (the point only);
    a run without an excess makes it cannot be computed."""
    out = dict(ln_T_time=None, T_time_s=None, outcome=None, reason=None, runs=None)
    if ct["outcome"] != OUT:
        return dict(out, outcome=ct["outcome"], reason=ct["reason"])
    by_t = sorted(row["pts"], key=lambda r: r["T"])
    bad = [f"{r['run_id']}：{excess[r['run_id']]['outcome']}" for r in by_t if excess[r["run_id"]]["excess_s"] is None]
    if bad:
        return dict(out, outcome="計算できない（超過が出ないrunがある）", reason="；".join(bad))
    vals = [times[r["run_id"]]["T_run_s"] + excess[r["run_id"]]["excess_s"] for r in by_t]
    if any(v <= 0 for v in vals):
        return dict(out, outcome="計算できない（T_run＋超過が0以下のrunがある）")
    point = float(J.steps_at(row["xs"], [math.log(v) for v in vals], row["ln_T_star"]))
    return dict(out, ln_T_time=point, T_time_s=math.exp(point), outcome=OUT, runs=[r["run_id"] for r in by_t])


# ----------------------------------------------------------------------------- Q2: sec. 9, theta not calibrated

NOCAL_ROLES = (("nocal_up", "adapt_up"), ("nocal_s1", "adapt_s1"))
NOCAL_NOTE = "1本ずつなので、runの揺れの幅は分からない（参考として11節のσ̂_lnWを並べる）。"


def over_bstar(w, bstar):
    """Sec. 9 and reading 32: W / b*(0950) as sec. 6's q: the point from b*(0950)'s point value (cannot be computed when
    it is a bound or undetermined), the interval of the npz's draws (BS.ratio, BS.interval and sec. 6's guard); b*'s
    JSON failing its check makes both cannot be computed, the npz alone the interval."""
    out = dict(point=None, point_outcome=None, interval=None, interval_outcome=None, marks=[])
    if not bstar["json_ok"]:
        return dict(out, point_outcome=NOT_BSTAR, interval_outcome=NOT_BSTAR, reason=bstar["json_reason"])
    if any(bstar["rho"][lv]["point_bstar"][1] in BOUND_STATUS for lv in MAIN_LEVELS_Q):
        out["point_outcome"] = "計算できない（b*が界か未定）"
    else:
        out.update(point=float(BS.ratio(w, bstar["levels"][J.BASE_LEVEL]["tokens"])), point_outcome=OUT)
    if not bstar["npz_ok"]:
        return dict(out, interval_outcome=NOT_BSTAR, reason=bstar["npz_reason"])
    out["interval"], out["marks"] = q_interval(BS.ratio(w, bstar["draws"][J.BASE_LEVEL]))
    return dict(out, interval_outcome=OUT, reason=None)


def nocal_part(res, info, bstar, sigma_lnw):
    """Sec. 9 (reading 32): the base level's nocal_up and nocal_s1 runs counted by 2a, W / b*(0950), and the calibrated
    run's of the same estimator (sec. 6's W(0950, e)); a run 2a did not count cannot be computed, with 2a's why."""
    counted = {r["label"]: r for r in res["runs"] if r["counted"]}
    roles = {}
    for role, cal in NOCAL_ROLES:
        e = dict(label=first_label(role, J.BASE_LEVEL), estimator=L.ESTIMATOR_OF[role])
        for key, rl in (("run", role), ("calibrated", cal)):
            label = first_label(rl, J.BASE_LEVEL)
            r = counted.get(label)
            x = dict(run_id=None, label=label, outcome=None, reason=None, W_float=None, w_over_bstar_0950=None)
            if r is None:  # reading 41: 2a's why of the runs, else of the unledgered ones, else none
                whys = [f"{q['run_id']}：{q['why']}" for q in res["runs"] if q["label"] == label]
                whys = whys or [f"job {u['job']}：{u['why']}" for u in res.get("unledgered") or [] if u["label"] == label]
                x.update(outcome="計算できない（2aが数えたrunがない）", reason="；".join(whys) or "runがない")
            else:
                w, why = window_of(info[r["run_id"]])
                x["run_id"] = r["run_id"]
                if w is None:
                    x.update(outcome=NOT_REC, reason="、".join(why))
                else:
                    x.update(outcome=OUT, W_float=float(w), w_over_bstar_0950=over_bstar(w, bstar))
            e[key] = x
        roles[role] = e
    tokens = None
    if bstar["json_ok"] and not any(bstar["rho"][lv]["point_bstar"][1] in BOUND_STATUS for lv in MAIN_LEVELS_Q):
        tokens = bstar["levels"][J.BASE_LEVEL]["tokens"]
    return dict(roles=roles, bstar_0950_tokens=tokens, sigma_hat_lnW_reference=sigma_lnw, note=NOCAL_NOTE)


# ----------------------------------------------------------------------------- Q2: sec. 10, the descriptions of D

class LineCurve(J.Curve):
    """Sec. 10 (a): 2a's curve of the same points with each segment the line in (ln tokens, ln steps), 2a's branch
    where A <= 0 (reading 33)."""

    def ln_k(self, i):
        j = min(bisect.bisect_right(self.idx, i) - 1, len(self.idx) - 2)
        (i1, _, k1), (i2, _, k2) = self.nodes[j], self.nodes[j + 1]
        if i == i1:
            return k1
        if i == i2:
            return k2
        return k1 + (i - i1) / (i2 - i1) * (k2 - k1)


def line_curve_of(ctx, lnk):
    c = J.curve_of(ctx, lnk)
    return LineCurve(c.nodes, ctx["gaps"], ctx["missing"]) if isinstance(c, J.Curve) else c


def all_points_curve_of(ctx, lnk):
    """Sec. 10 (d): every curve point (3.2's 4 not applied) through 2a's Curve; 'kstar' and 'F2' as J.curve_of."""
    nodes = []
    for j, b in enumerate(ctx["batches"]):
        if ctx["cls"][b] == "curve":
            if math.isnan(lnk[j]):
                return "kstar"
            nodes.append((ctx["idx"][b], b, float(lnk[j])))
    return J.Curve(nodes, ctx["gaps"], ctx["missing"]) if len(nodes) >= 2 else "F2"


def d_record(point_curve, curves, row, lnT, lnS):
    """D of the point values and of each draw pair through J.judge_draw (2a's grid candidates, 3.2's 3, 5, F1, F2 and
    the ends), the interval J.interval and the undetermined draws by kind."""
    d, q, side, kind, _ = J.judge_draw(point_curve, row["ln_T_star"], row["ln_steps_star"])
    D, kinds = np.full(len(lnT), np.nan), {}
    for k in range(len(lnT)):
        dk, _, _, kk, _ = J.judge_draw(curves[k], float(lnT[k]), float(lnS[k]))
        if kk is None:
            D[k] = dk
        else:
            kinds[kk] = kinds.get(kk, 0) + 1
    iv = J.interval(D)
    return dict(D_point=J.num(d), Q=q, side=side, point_kind=kind, lo=iv["lo"], hi=iv["hi"],
                n_undetermined=iv["n_undetermined"], kinds=kinds)


UNDEF, UNDET = "undefined", "undetermined"


# On 2a's curve (after 3.2's 4) every segment has A > 0: A <= 0 means x2 K2 <= x1 K1, the larger batch with no more
# tokens and fewer steps, which 3.2's 4 removes. So sec. 10 (b) solves A + C/b only (tokens = 524,288 (A x + C)).

def seg_ln_k_at_tokens(curve, j, lnT):
    """ln K on segment j where ln tokens = lnT (A + C/b solved; a point's own value at its tokens)."""
    (i1, _, k1), (i2, _, k2) = curve.nodes[j], curve.nodes[j + 1]
    if lnT == J.lnb(i1) + k1:
        return k1
    if lnT == J.lnb(i2) + k2:
        return k2
    a, c = curve.segs[j]
    x = (math.exp(lnT) / J.B1 - c) / a
    return math.log(a + c / x)


def seg_ln_tokens_at_steps(curve, j, lnS):
    """ln tokens on segment j where ln K = lnS (as seg_ln_k_at_tokens)."""
    (i1, _, k1), (i2, _, k2) = curve.nodes[j], curve.nodes[j + 1]
    if lnS == k1:
        return J.lnb(i1) + k1
    if lnS == k2:
        return J.lnb(i2) + k2
    a, c = curve.segs[j]
    x = c / (math.exp(lnS) - a)
    return math.log(J.B1 * (a * x + c))


def delta_s_t(curve, lnT, lnS):
    """Sec. 10 (b) of one curve and P: (Δ_S, Δ_T), each a float, UNDEF (ln T* outside the points' tokens, ln steps*
    outside their steps) or UNDET (no curve, P nan, or the solved point on a segment around a point without K*). After
    3.2's 4 the points' tokens rise and steps fall with b, so the segment is found from the points."""
    if isinstance(curve, str) or math.isnan(lnT) or math.isnan(lnS):
        return UNDET, UNDET
    toks = [J.lnb(i) + k for i, _, k in curve.nodes]
    ks = [k for _, _, k in curve.nodes]
    groups = {(g[0], g[1]) for g in curve.groups}

    def solve(segs, f):
        if not segs:
            return UNDEF
        if any((curve.nodes[j][0], curve.nodes[j + 1][0]) in groups for j in segs):
            return UNDET
        return f(segs[0])
    ds = solve([j for j in range(len(toks) - 1) if toks[j] <= lnT <= toks[j + 1]],
               lambda j: lnS - seg_ln_k_at_tokens(curve, j, lnT))
    dt = solve([j for j in range(len(ks) - 1) if ks[j + 1] <= lnS <= ks[j]],
               lambda j: lnT - seg_ln_tokens_at_steps(curve, j, lnS))
    return ds, dt


def delta_summary(point, values, what):
    """H6 and sec. 10 (b): the undefined draws outside the 2.5% rule; the undetermined ones nan in J.interval over the
    defined; the share of the rest, marked when below 97.5% (the quantiles are then of a conditional distribution)."""
    n = len(values)
    undef, und = sum(v == UNDEF for v in values), sum(v == UNDET for v in values)
    arr = np.array([np.nan if v == UNDET else v for v in values if v != UNDEF], dtype=float)
    iv = J.interval(arr) if len(arr) else dict(lo=None, hi=None, n_undetermined=0)
    rest = n - undef - und
    status = OUT if not isinstance(point, str) else (f"定義できない（{what}）" if point == UNDEF else "未定")
    return dict(point=None if isinstance(point, str) else point, point_outcome=status, n_draws=n, n_undefined=undef,
                n_undetermined=und, n_rest=rest, share_rest=rest / n, lo=iv["lo"], hi=iv["hi"],
                marks=["conditional_quantiles"] if rest * 40 < 39 * n else [])


def dominance(ctx, row, lnk, lnT, lnS):
    """Sec. 10 (c): for each Anvil curve point (before 3.2's 4), P wins both (T* < tokens and steps* < K*), loses both
    or neither, at the point values; 'no point beats P in both and P beats one or more in both' at the point values and
    its share of the draws (a draw with a nan in P or a point is undetermined)."""
    cols = [j for j, b in enumerate(ctx["batches"]) if ctx["cls"][b] == "curve"]
    lb = np.array([J.lnb(ctx["idx"][ctx["batches"][j]]) for j in cols])
    pk = np.array([ctx["point"][j] for j in cols], dtype=float)
    T, S = row["ln_T_star"], row["ln_steps_star"]
    win, lose = (T < lb + pk) & (S < pk), (T > lb + pk) & (S > pk)
    points = {str(ctx["batches"][j]): "両方で勝つ" if w else "両方で負ける" if lo else "どちらでもない"
              for j, w, lo in zip(cols, win, lose)}
    K = lnk[:, cols]
    tt, ss = np.asarray(lnT)[:, None], np.asarray(lnS)[:, None]
    with np.errstate(invalid="ignore"):
        wins, loses = (tt < lb + K) & (ss < K), (tt > lb + K) & (ss > K)
    und = np.isnan(lnT) | np.isnan(lnS) | np.isnan(K).any(axis=1)
    holds = ~loses.any(axis=1) & wins.any(axis=1) & ~und
    n = len(lnT)
    return dict(points=points, holds_point=bool(not lose.any() and win.any()), n_holds=int(holds.sum()),
                n_not=int(n - holds.sum() - und.sum()), n_undetermined=int(und.sum()), share_holds=float(holds.sum()) / n)


def interval_pair(bbar, bs, batches):
    """Sec. 10 (e) and H5: the two batches from Bridges-2's points bs (after 3.2's 2 and 4) and b-bar, decided once:
    b_j <= b-bar < b_j+1 inside (the largest point and the one inside it when b-bar is the largest); outside, the end on
    b-bar's side and the level's Anvil fixed batch just beyond it, else the point just inside. (pair, how) or a reason."""
    if not bs:
        return None, "計算できない（Bridges-2の曲線の点がない）"
    if bs[0] <= bbar <= bs[-1]:
        if len(bs) < 2:
            return None, "計算できない（Bridges-2の曲線の点が1つ）"
        j = len(bs) - 2 if bbar >= bs[-1] else max(i for i in range(len(bs)) if bs[i] <= bbar)
        return ((bs[j], bs[j + 1]), "inside"), None
    above = bbar > bs[-1]
    end = bs[-1] if above else bs[0]
    beyond = sorted(b for b in batches if (b > end if above else b < end))
    if beyond:
        return (tuple(sorted((end, beyond[0] if above else beyond[-1]))), "outside_next"), None
    if len(bs) >= 2:
        return ((bs[-2], bs[-1]) if above else (bs[0], bs[1]), "outside_inner"), None
    return None, "計算できない（Bridges-2の曲線の点が1つで、すぐ外のAnvilの固定batchもない）"


LOSES = "loses"  # sec. 10 (e): one of the two points loses to the other (a draw undetermined)


def interval_points(row, ctx, level, bstar, lnk, lnT, lnS):
    """Sec. 10 (e): D of the two Anvil points of the interval only (3.2's 4 applied, no gap or missing point)."""
    out = dict(outcome=None, reason=None, bbar_tokens=None, bridges2_points=None, pair=None, how=None, D_point=None,
               Q=None, side=None, point_kind=None, lo=None, hi=None, n_undetermined=None, kinds=None)
    if not bstar["json_ok"]:
        return dict(out, outcome=NOT_BSTAR, reason=bstar["json_reason"])
    bbar = math.exp(row["ln_T_star"] - row["ln_steps_star"])
    out["bbar_tokens"] = bbar
    pts = sorted((b, k) for b, kind, k in bstar["levels"][level]["batches"] if kind == "value" and k is not None and k > 0)
    try:
        nodes = [(grid_of(b), b, math.log(k)) for b, k in pts]
    except ValueError as e:
        return dict(out, outcome=f"計算できない（Bridges-2の曲線：{e}）")
    bs = [n[1] for n in J.undominated(nodes)]
    out["bridges2_points"] = bs
    got, why = interval_pair(bbar, bs, ctx["batches"])
    if why is not None:
        return dict(out, outcome=why)
    (pair, how) = got
    out.update(pair=list(pair), how=how)
    for b in pair:
        if ctx["cls"].get(b) != "curve":
            return dict(out, outcome=f"計算できない（{b}はAnvilの曲線の点でない：測っていないかK*が点の値で出ない）")
    js = [ctx["batches"].index(b) for b in pair]

    def curve2(v):
        if any(math.isnan(x) for x in v):
            return "kstar"
        nodes2 = J.undominated([(ctx["idx"][b], b, float(x)) for b, x in zip(pair, v)])
        return J.Curve(nodes2, [], set()) if len(nodes2) == 2 else LOSES
    pc = curve2([ctx["point"][j] for j in js])
    if pc == LOSES:
        return dict(out, outcome="計算できない（2点の一方が負ける。R2の1の作り方なら、もう1点を足す場面）")
    rec = d_record(pc, [curve2(lnk[k, js]) for k in range(len(lnT))], row, lnT, lnS)
    return dict(out, outcome=OUT, **rec)


def d_part(res, d, bstar):
    """Sec. 10 (reading 33): (a)-(e) of each configuration with 5's draw pairs (2a's or made by 2b), of case (a) with
    two or more curve points; no word."""
    out, cache = {}, {}
    for unit, c in d["configs"].items():
        row, kind, lnT, lnS = c["row"], c["kind"], c["lnT"], c["lnS"]
        level = row["level"]
        e = dict(outcome=None, reason=None, draws=kind, marks=draws_marks(kind), **{x: None for x in D_ITEMS})
        out[unit] = e
        if row["case"] != "a":
            e.update(outcome=not_case_a(row), reason=f"場合{row['case']}")
            continue
        if level not in cache:
            ctx = J.level_context(level, res["fixed"], res["runs"])
            lnk = res["_draws"][f"fixed_lnk_{level}"]
            cache[level] = (ctx, lnk) if ctx["n_curve"] < 2 else (
                ctx, lnk, [J.curve_of(ctx, lnk[k]) for k in range(len(lnk))],
                [line_curve_of(ctx, lnk[k]) for k in range(len(lnk))],
                [all_points_curve_of(ctx, lnk[k]) for k in range(len(lnk))])
        ctx, lnk = cache[level][:2]
        if ctx["n_curve"] < 2:
            e.update(outcome="計算できない（曲線の点が2つ未満）", reason="10節の対象は曲線の点が2つ以上の構成")
            continue
        curves, lines, alls = cache[level][2:]
        e["a"] = d_record(line_curve_of(ctx, ctx["point"]), lines, row, lnT, lnS)
        point_curve = J.curve_of(ctx, ctx["point"])
        ps, pt = delta_s_t(point_curve, row["ln_T_star"], row["ln_steps_star"])
        vals = [delta_s_t(curves[k], float(lnT[k]), float(lnS[k])) for k in range(len(lnT))]
        e["b"] = dict(delta_S=delta_summary(ps, [v[0] for v in vals], "ln T*が節のtokenの範囲の外"),
                      delta_T=delta_summary(pt, [v[1] for v in vals], "ln steps*が節のstepの範囲の外"))
        e["c"] = dominance(ctx, row, lnk, lnT, lnS)
        e["d"] = d_record(all_points_curve_of(ctx, ctx["point"]), alls, row, lnT, lnS)
        e["e"] = interval_points(row, ctx, level, bstar, lnk, lnT, lnS)
        e["outcome"] = OUT
    return out


# ----------------------------------------------------------------------------- Q2: sec. 11, the repeats

def b_segments(rows):
    """The constant-B segments of a run's steps: [(read before the first step, read after the last, B, first step,
    last step)]."""
    segs = []
    for r in rows:
        if segs and segs[-1][2] == r["B_actual"]:
            a = segs[-1]
            segs[-1] = (a[0], r["read"] + r["B_actual"], a[2], a[3], r["step"])
        else:
            segs.append((r["read"], r["read"] + r["B_actual"], r["B_actual"], r["step"], r["step"]))
    return segs


def b_changes(rows):
    """Where B changed: [read before the update of the step whose B changed, its B]."""
    return [[r["read"], r["B_actual"]] for a, r in zip(rows, rows[1:]) if r["B_actual"] != a["B_actual"]]


def b_diff_integral(rows_a, rows_b, T):
    """Reading 34: the integral over x (consumed tokens) from 0 to T of |ln B_a(x) - ln B_b(x)|, B constant on each
    step, divided by T."""
    sa, sb = b_segments(rows_a), b_segments(rows_b)
    i = j = x = 0
    parts = []
    while x < T and i < len(sa) and j < len(sb):
        end = min(sa[i][1], sb[j][1], T)
        parts.append((end - x) * abs(math.log(sa[i][2]) - math.log(sb[j][2])))
        x = end
        i += sa[i][1] == end
        j += sb[j][1] == end
    return math.fsum(parts) / T


def sigma_of(diffs, n_want, cannot):
    """sqrt(sum d^2 / (2 x 3)) when the three pairs are there (reading 34), else cannot (and the pairs' as a record)."""
    if len(diffs) == n_want and all(v is not None for v in diffs):
        return dict(value=math.sqrt(math.fsum(v * v for v in diffs) / (2 * n_want)), outcome=OUT, reason=None,
                    partial=None)
    got = [v for v in diffs if v is not None]
    return dict(value=None, outcome=f"計算できない（{cannot}）", reason=None,
                partial=None if not got else dict(n=len(got), value=math.sqrt(math.fsum(v * v for v in got) /
                                                                                (2 * len(got)))))


def replicates_part(res, info, times):
    """Sec. 11 (reading 34): 2a's three pairs (sigma_hat's) with 2a's ΔL and Δln steps, the steps' ratio, both runs' W
    and its ratio, T_run and Δln T_run, the B changes and the integral of |Δln B|; sigma-hat_time, sigma-hat_lnW,
    sigma-hat_time / sigma-hat_steps and 2a's residual sigma of each configuration."""
    sig = res["sigma"]
    steps = {r["run_id"]: r["steps"] for r in res["runs"]}
    pairs = []
    for p in sig["pairs"]:
        rep, ada = p["rep"], p["adapt"]
        xr, xa = info.get(rep), info.get(ada)
        e = dict(level=p["level"], rep_run_id=rep, adapt_run_id=ada, dL=p["dL"], dlns=p["dlns"],
                 steps_rep=steps.get(rep), steps_1=steps.get(ada), steps_ratio=None, W_rep=None, W_1=None,
                 W_ratio=None, dlnW=None, T_run_rep_s=None, T_run_1_s=None, dln_T_run=None, B_changes_rep=None,
                 B_changes_1=None, B_diff_integral=None, marks=[])
        if e["steps_rep"] and e["steps_1"]:
            e["steps_ratio"] = e["steps_rep"] / e["steps_1"]
        wr, why_r = window_of(xr) if xr else (None, ["not_a_run_of_describe"])
        wa, why_a = window_of(xa) if xa else (None, ["not_a_run_of_describe"])
        e["marks"] = [f"{rid}: {w}" for rid, ws in ((rep, why_r), (ada, why_a)) for w in ws]
        if wr is not None and wa is not None:
            e.update(W_rep=float(wr), W_1=float(wa), W_ratio=float(wr / wa), dlnW=math.log(wr) - math.log(wa))
        tr, ta = (times.get(rid, {}).get("T_run_s") for rid in (rep, ada))
        e.update(T_run_rep_s=tr, T_run_1_s=ta)
        if tr is not None and ta is not None:
            e["dln_T_run"] = math.log(tr) - math.log(ta)
        if xr and xa and xr["rows"] is not None and xa["rows"] is not None:
            e.update(B_changes_rep=b_changes(xr["rows"]), B_changes_1=b_changes(xa["rows"]),
                     B_diff_integral=b_diff_integral(xr["rows"], xa["rows"], L.T_FIRST))
        pairs.append(e)
    n = len(J.LEVELS)
    miss = "3組がそろわない" if len(pairs) != n else None
    st = sigma_of([e["dln_T_run"] for e in pairs], n, miss or "T_runが出ないrunがある")
    sw = sigma_of([e["dlnW"] for e in pairs], n, miss or "窓Wの値が出ないrunがある")
    steps_hat = sig["sigma_hat_steps"]
    if st["value"] is None:
        ratio = dict(value=None, outcome="計算できない（σ̂_timeが出ない）")
    elif not steps_hat:
        ratio = dict(value=None, outcome="定義できない（σ̂_stepsが0か、ない）")
    else:
        ratio = dict(value=st["value"] / steps_hat, outcome=OUT)
    return dict(pairs=pairs, n_pairs=len(pairs), sigma_hat_time=st, sigma_hat_lnW=sw, sigma_hat_steps=steps_hat,
                time_over_steps=ratio,
                residual_sigma={u: c["residual_sigma"] for u, c in res["configs"].items()})


# ----------------------------------------------------------------------------- Q2: figure F5's data (sec. 13)

F5_COLUMNS = ("level", "role", "run_id", "first_step", "last_step", "read_start", "read_end", "B", "line", "marks")
F5_NOTE = "8.0の列（ledgerのdn、なければinput2b/のs3_steps.jsonl）のbatch。推定値の列は描かない（H11）。"
F5_NOTE_ALT = "2aの数え方に依らない（ledgerでcompleteの1本目の予算のrun）。"
F5_NOTE_CAL = "較正のrunの印はledgerのcalibration_runによる（2aの、計画の版による決めとは出どころが別）。"  # reading 45 (d)


def line_of(r):
    """The line of F5: dashed for a run marked invalid, dotted for a calibration run (sec. 5's other way)."""
    return "dashed" if r.get("invalid") else "dotted" if r.get("calibration") else "solid"


def run_marks(r):
    return [m for m, on in (("invalid", r.get("invalid")), ("calibration", r.get("calibration"))) if on]


def f5_part(runs, info, missing, notes):
    """Sec. 13 (reading 35): F5's rows, each run's constant-B segments from 8.0's steps, and its record."""
    rows, rec = [], {}
    for r in runs:
        x = info[r["run_id"]]
        e = dict(level=r["level"], role=r["role"], outcome=OUT, reason=None, n_segments=None, line=line_of(r),
                 marks=run_marks(r))
        rec[r["run_id"]] = e
        if x["rows"] is None:
            e.update(outcome=NOT_REC, reason=steps_reason(x["problems"]))
            continue
        segs = b_segments(x["rows"])
        e["n_segments"] = len(segs)
        rows += [dict(level=r["level"], role=r["role"], run_id=r["run_id"], first_step=s[3], last_step=s[4],
                      read_start=s[0], read_end=s[1], B=s[2], line=e["line"], marks=e["marks"]) for s in segs]
    return dict(runs=rec, missing=missing, notes=list(notes)), rows


def f5_runs(runs):
    """The first-budget runs of the three configurations, in level and configuration order."""
    order = {(lv, role): i for i, (lv, role) in enumerate((lv, role) for lv in J.LEVELS for role in P.CONFIG_ROLES)}
    pick = [r for r in runs if r["role"] in P.CONFIG_ROLES and r["T"] == L.T_FIRST]
    return sorted(pick, key=lambda r: (order[(r["level"], r["role"])], J.order_key(r)))


# ----------------------------------------------------------------------------- Q2: the per-run parts together

def per_run_q2(runs, recs, info, times, inp):
    """8.2-8.4 of each run (the parts that depend on no result of 2a)."""
    k = eight_consts()
    t8, records, dn, excess, file_kinds = {}, {}, {}, {}, {}
    for r in runs:
        rid, x = r["run_id"], info[r["run_id"]]
        rec = recs[rid]
        files = run_files(rid, x, inp)
        file_kinds[rid] = {name: kind for name, (_, kind) in files.items()}
        t8[rid] = run_time8(r["role"], x, times[rid], k)
        records[rid] = dict(role=r["role"], level=r["level"], T=r["T"], **run_record(x, rec, files),
                            **{m: r[m] for m in ("invalid", "calibration") if m in r})
        dn[rid] = dict(role=r["role"], level=r["level"], **run_dn(x, rec, files))
        excess[rid] = run_excess(r["role"], x, times[rid], rec, files)
    return k, t8, records, dn, excess, file_kinds


def compute_q2(res, recs, d, bstar):
    """Secs. 8.2-8.4, 9-11 and 13 (Q2) on run()'s result, after Q1 (its values are not changed)."""
    runs, info, times = d["runs"], d["info"], d["times"]
    k, t8, records, dn, excess, file_kinds = per_run_q2(runs, recs, info, times, d["inp"])
    fixed8, fastest8, configs8, cex = {}, {}, {}, {}
    for level in J.LEVELS:
        ctx = J.level_context(level, res["fixed"], res["runs"])
        f, fast = fixed_time8(res, level, ctx, k)
        fixed8.update(f)
        fastest8[level] = fast
    for unit, c in d["configs"].items():
        configs8[unit] = config_time8(c["row"], d["ctime"][unit], t8)
        if c["row"]["role"] in EXCESS_ROLES:
            cex[unit] = config_excess(c["row"], d["ctime"][unit], times, excess)
    fixed_runs = sorted((r for r in res["runs"] if r["counted"] and r["fixed"]), key=J.order_key)
    reps = replicates_part(res, info, times)
    counted = {r["label"] for r in res["runs"] if r["counted"]}
    missing = [dict(level=lv, role=role, label=first_label(role, lv),
                    why=[f"{r['run_id']}：{r['why']}" for r in res["runs"] if r["label"] == first_label(role, lv)])
               for lv in J.LEVELS for role in P.CONFIG_ROLES if first_label(role, lv) not in counted]
    f5, f5_rows = f5_part(f5_runs(runs), info, missing, (F5_NOTE,))
    return dict(
        canonical=None, path="main",
        time8=dict(constants=k, runs=t8, fixed=fixed8, fastest=fastest8, configs=configs8),
        records=dict(runs=records, fixed={r["run_id"]: fixed_record(r, recs[r["run_id"]]) for r in fixed_runs},
                     by_unit=by_unit(runs, recs)),
        dn=dict(runs=dn), time_excess=dict(runs=excess, configs=cex),
        nocal=nocal_part(res, info, bstar, reps["sigma_hat_lnW"]), d_describe=d_part(res, d, bstar),
        replicates=reps, f5=f5, f5_rows=f5_rows, file_kinds=file_kinds)


# ----------------------------------------------------------------------------- sec. 5's other way (reading 24)

def alt_runs(recs_list):
    """Reading 24: the runs of the copy's ledgers, not 2a's count: complete with an end_time by t* (read as 2a's
    count), of L.COPY_ROLES and fixed; those marked invalid (the ledger tool's mark) or with calibration_run are kept
    and marked. A complete run that ended after t* gives its unit and end time only; an end_time that cannot be read
    is listed."""
    copy, fixed, after, unread = [], [], {}, []
    for rec in recs_list:
        rid = rec.get("run_id")
        p = L.parse_run_id(rid) if isinstance(rid, str) else None
        if p is None or rec.get("status") != "complete":
            continue
        try:
            end = J.offset_time(rec.get("end_time"), f"{rid} end_time")
        except J.JudgeError:
            unread.append(rid)
            continue
        unit = P.unit_of(dict(role=p["role"], level=p["level"], batch_tokens=p["batch_tokens"]))
        if end > J.T_STAR:
            after.setdefault(unit, []).append(end.isoformat())
            continue
        r = dict(run_id=rid, label=p["label"], role=p["role"], level=p["level"], job=p["job"], unit=unit,
                 T=p["tokens"], batch=p["batch_tokens"], K=p["train_steps"], invalid=J.SL.is_invalid(rec),
                 calibration=rec.get("calibration_run") is not None)
        (fixed if p["role"] == "fixed" else copy).append(r)
    return (sorted(copy, key=J.order_key), sorted(fixed, key=J.order_key),
            {u: sorted(v) for u, v in sorted(after.items())}, sorted(unread))


def shown_not(fields, **given):
    return dict({f: None for f in fields}, outcome=NOT_SHOWN, **given)


Q_FIELDS = ("role", "run_id", "base_run_id", "reason", "reasons", "W", "W_base", "W_float", "W_base_float", "W_ratio",
            "rho_point", "R_point", "bstar_point_status", "band_f", "interval", "marks", "w_spread_interval", "word")
REF_FIELDS = ("word", "reason", "R_point", "rho_point", "bstar_point_status", "interval", "marks")
CT_FIELDS = ("reason", "case", "draws", "extrapolated", "ln_T_time", "T_time_s", "interval", "cost_s", "cost_share",
             "cost_reason", "marks")
NAGA_FIELDS = ("reason", "N", "one_minus_N", "ln_N", "interval", "draws", "marks")
C2A_FIELDS = ("role_kind", "case", "state", "word", "reason", "why", "ln_T_star", "ln_steps_star", "extrapolated",
              "runs")


def fixed_units(repo):
    """The fixed units of 2a's rows without run(): the main levels' FIXED_BATCHES, the base level's four batches of
    the committed JSON (none if it cannot be read)."""
    try:
        base = J.read_base_batches(repo)
    except J.JudgeError:
        base = []
    return [(lv, b) for lv in J.LEVELS for b in (L.FIXED_BATCHES if lv in J.MAIN_LEVELS else base)]


def compute_alt(recs, inp, snap, repo, check):
    """Reading 24: sec. 5's other way. The values that do not depend on 2a's result (8.0, T_run, 8.2-8.4 of each run,
    W, F5) of the runs alt_runs chooses; every other field in its place with NOT_SHOWN and null values."""
    copy, fixed, after, unread = alt_runs(list(recs.values()))
    info, whole = step_lists(copy, recs, inp, snap)
    if whole is not None:
        inp = dict(inp, used=False, reason=whole, missing=[], kind="steps_differ_2plus")
    times = {r["run_id"]: dict(role=r["role"], level=r["level"], T=r["T"], **run_time(r["role"], info[r["run_id"]]))
             for r in copy}
    k, t8, records, dn, excess, file_kinds = per_run_q2(copy, recs, info, times, inp)
    units = [f"{role}_mu{lv}" for lv in J.LEVELS for role in P.CONFIG_ROLES]  # compute's order
    q = {}
    for lv in MAIN_LEVELS_Q:
        for est, role in ESTIMATOR_ROLES:
            q[f"{lv}_{est}"] = shown_not(Q_FIELDS, role=role, band_f=F_BAND[lv], marks=[], reasons=[])
        q[f"{lv}_reference"] = shown_not(REF_FIELDS, marks=[])
    fixed_u = fixed_units(repo)
    steps = {rid: dict(source="dn" if x["dn"] is not None else ("s3_steps.jsonl" if x["rows"] else None),
                       n_steps=None if x["rows"] is None else len(x["rows"]), problems=x["problems"],
                       marks=x["marks"], input2b_files=sorted(x["files"])) for rid, x in info.items()}
    counts = dict(n_copy=len(copy), n_fixed=len(fixed), n_invalid=sum(r["invalid"] for r in copy + fixed),
                  n_calibration=sum(r["calibration"] for r in copy),
                  after_t_star={u: dict(n=len(v), end_times=v) for u, v in after.items()},
                  n_after_t_star=sum(len(v) for v in after.values()), end_time_unreadable=unread)
    notes = [F5_NOTE_ALT, F5_NOTE, F5_NOTE_CAL]
    f5r = f5_runs(copy)
    n_inv, n_cal = sum(bool(r["invalid"]) for r in f5r), sum(bool(r["calibration"]) for r in f5r)
    notes.append(f"図F5に描く1本目の予算のrunのうち、無効の印のあるrun {n_inv}本（破線）、較正のrun {n_cal}本（点線）。")
    notes.append("t*の後に終わったrun（値を出さない。構成ごとの本数と終わった時刻）：" + (
        "；".join(f"{u} {len(v)}本（{'、'.join(v)}）" for u, v in after.items()) if after else "なし"))
    f5, f5_rows = f5_part(f5r, info, [], notes)
    return dict(
        inp=inp, times=times, runs=copy, info=info, steps=steps,
        q=q, q_conclusion=dict(text=None, counts=None),
        naga={u: shown_not(NAGA_FIELDS, marks=[]) for u in units},
        ctime={u: shown_not(CT_FIELDS, marks=[]) for u in units},
        fixed={f"fixed_mu{lv}_B{b}": dict(shown_not(("class", "K_star", "t_s", "T_fix_s", "ln_T_fix", "interval",
                                                     "reason")), batch=b) for lv, b in fixed_u},
        fastest={lv: shown_not(("batch_point", "T_s", "ln_T", "interval", "reason")) for lv in J.LEVELS},
        f4={}, configs_2a={f"{role}_mu{lv}": shown_not(C2A_FIELDS) for role in P.CONFIG_ROLES for lv in J.LEVELS},
        q2=dict(
            canonical=check, path="alternative", alternative=counts,
            time8=dict(constants=k, runs=t8,
                       fixed={f"fixed_mu{lv}_B{b}": dict(shown_not(("lo_s", "hi_s", "reason")), batch=b)
                              for lv, b in fixed_u},
                       fastest={lv: shown_not(("lo_s", "hi_s", "batch_lo", "batch_hi", "reason")) for lv in J.LEVELS},
                       configs={u: shown_not(PARTS8 + ("reason",), marks=[]) for u in units}),
            records=dict(runs=records, fixed={r["run_id"]: fixed_record(r, recs[r["run_id"]]) for r in fixed},
                         by_unit=by_unit(copy, recs)),
            dn=dict(runs=dn),
            time_excess=dict(runs=excess, configs={u: shown_not(("ln_T_time", "T_time_s", "reason", "runs"))
                                                   for u in units if u.split("_mu")[0] in EXCESS_ROLES}),
            nocal=dict(roles={role: shown_not(("label", "estimator", "run", "calibrated")) for role, _ in NOCAL_ROLES},
                       bstar_0950_tokens=None, sigma_hat_lnW_reference=None, note=NOCAL_NOTE),
            d_describe={u: shown_not(("reason", "draws") + D_ITEMS, marks=[]) for u in units},
            replicates=dict(shown_not(("sigma_hat_time", "sigma_hat_lnW", "sigma_hat_steps", "time_over_steps",
                                       "residual_sigma")), pairs=[], n_pairs=None),
            f5=f5, f5_rows=f5_rows, file_kinds=file_kinds))


# ----------------------------------------------------------------------------- the outputs (sec. 14)

def configs_2a(res):
    """2a's values of the nine configurations, copied (sec. 5: never computed again)."""
    out = {}
    for unit, c in res["configs"].items():
        out[unit] = dict(role_kind=c["role_kind"], case=c["case"], state=c["state"], outcome=c["outcome"],
                         word=c["word"], reason=c["reason"], why=c["why"], ln_T_star=c["ln_T_star"],
                         ln_steps_star=c["ln_steps_star"], extrapolated=c["extrapolated"], runs=c["runs"])
    return out


def describe_record(res, d, meta):
    """describe.json: every value and the intermediate ones (secs. 14; readings 6, 7, 27, 31 and 36). Q1's fields keep
    their names and form; Q2's are new top-level keys after them."""
    inp, q2 = d["inp"], d["q2"]
    time_runs = {rid: {k: v for k, v in t.items()} for rid, t in d["times"].items()}
    return dict(
        schema=DESCRIBE_SCHEMA, scope=SCOPE,
        not_implemented=[dict(item=a, section=b, reason=c) for a, b, c in NOT_IMPLEMENTED],
        **meta,
        input2b=dict(used=inp["used"], reason=inp["reason"], manifest2b_sha256=inp["manifest2b_sha256"],
                     missing=[list(x) for x in inp["missing"]],
                     runs={rid: dict(marks=s["marks"], input2b_files=s["input2b_files"])
                           for rid, s in d["steps"].items() if s["marks"] or s["input2b_files"]}),
        constants=dict(t_table={str(b): t for b, t in sorted(T_TABLE.items())},
                       c_table={str(b): c for b, c in sorted(C_TABLE.items())},
                       band_f={lv: f for lv, f in F_BAND.items()}, T_first=L.T_FIRST, I_probe=S3.I_PROBE,
                       quarter=QUARTER, f4_grid_step=F4_STEP),
        q=d["q"], q_conclusion=d["q_conclusion"], q_statements=list(Q_STATEMENTS),
        naganuma=d["naga"],
        time=dict(runs=time_runs, fixed=d["fixed"], fastest=d["fastest"], configs=d["ctime"]),
        configs_2a=d["configs_2a"] if "configs_2a" in d else configs_2a(res),
        steps=d["steps"],
        t4_notes=list(T4_NOTES),
        canonical=q2["canonical"], time8=q2["time8"], records=q2["records"], dn=q2["dn"],
        time_excess=q2["time_excess"], nocal=q2["nocal"], d_describe=q2["d_describe"], replicates=q2["replicates"],
        f5=q2["f5"], t4_notes_q2=list(T4_NOTES_Q2))


def num_text(x, digits=6):
    if x is None:
        return "-"
    if math.isinf(x):
        return "+∞" if x > 0 else "−∞"
    return f"{x:.{digits}g}"


def iv_text(iv, lo="lo", hi="hi", digits=6):
    if iv is None:
        return "-"
    if iv.get(lo) is None:
        return f"区間なし（未定 {iv['n_undetermined']}）"
    return f"[{num_text(iv[lo], digits)}, {num_text(iv[hi], digits)}]（未定 {iv['n_undetermined']}）"


def q_line(key, q):
    text = f"q {key}：{q['outcome']}"
    if q.get("word"):
        text += f"「{q['word']}」"
    if q.get("reason"):
        text += f"（{q['reason']}）"
    if q.get("R_point") is not None or q.get("interval") is not None:
        text += f"、R {num_text(q.get('R_point'))}、区間 {iv_text(q.get('interval'))}"
    if q.get("marks"):
        text += f"、印 {q['marks']}"
    return text


def q_conclusion_line(c):
    n = c["counts"]
    head = c["text"] or "2水準とも「支持」ではないので、数だけを書く"
    return (f"副の結論（muonh_up）：{head}（支持 {n[J.SUPPORT]}、否定 {n[J.NEGATE]}、決まらない {n[J.UNDECIDED]}、"
            f"行えなかった {n[CANNOT]}、{NOT_REC} {n[NOT_REC]}、{NOT_BSTAR} {n[NOT_BSTAR]}）")


def range_text(lo, hi, digits=6):
    return "-" if lo is None else f"[{num_text(lo, digits)}, {num_text(hi, digits)}]"


def plain_text(x):
    """A count or word of the appendix as it is; '-' for null as num_text (fix 1, G4)."""
    return "-" if x is None else str(x)


# Fix 1, G4: table_t4.md's line of sec. 10 in words (describe.json and the CSV are not changed)
HOLDS_TEXT = {True: "成り立つ", False: "成り立たない", None: "未定"}
DOMINANCE = "どの点にも両方で負けず、1点以上に両方で勝つ"


def flag_text(v):
    """Fix 2, H1 (reading 48): the copy's flag of an interval in words (null: the copy recorded none)."""
    if v is None:
        return "記録なし"
    return "あり" if v is True else "なし" if v is False else str(v)  # another value of a ledger as it is


def interp_text(it):
    """Fix 2, H1 (reading 48): the interpolated column of an interval in words: none for a B of the time table, its
    outcome when it was not computed, else its flag with the relative difference."""
    if it is None:
        return "内挿の欄なし（時間の表にあるB）"
    if it["outcome"] != OUT:
        return f"内挿の欄 {it['outcome']}"
    return f"内挿の欄の印 {flag_text(it['flag'])}（相対差 {num_text(it['rel_diff'])}）"


def d_point_text(r):
    """Sec. 10 (a), (d), (e): D's point value, or the kind of 2a's judge_draw when it has none."""
    return num_text(r["D_point"]) if r["D_point"] is not None else f"点の値なし（{r['point_kind']}）"


def delta_text(x):
    """Sec. 10 (b): Δ's point value or its outcome (定義できない（…）, 未定), and beside the interval the numbers of the
    draws, the undefined and the undetermined ones and the marks (the interval may be of a part of the draws: H6)."""
    point = num_text(x["point"]) if x["point"] is not None else x["point_outcome"]
    return (f"{point}〔{range_text(x['lo'], x['hi'])}、引き {x['n_draws']}、定義できない {x['n_undefined']}、未定 "
            f"{x['n_undetermined']}、残り {num_text(x['share_rest'], 4)}、印 {'、'.join(x['marks']) or '-'}〕")


def eight_text(t):
    """Sec. 13: the 8-card columns of T4 (the whole and its training and probe parts)."""
    if t["outcome"] != OUT:
        return t["outcome"]
    return (f"{range_text(t['lo_s'], t['hi_s'])}（学習 {range_text(t['train_lo_s'], t['train_hi_s'])}、probe "
            + (f"{range_text(t['probe_lo_s'], t['probe_hi_s'])}" if t["probe_lo_s"] is not None else "-") + "）"
            + (f"、印 {t['marks']}" if t.get("marks") else ""))


def config_t4(unit, c2a, ct, ng, t8):
    word = f"{c2a['outcome']}" + (f"「{c2a['word']}」" if c2a["word"] else "") + (
        f"（理由 {c2a['reason']}）" if c2a["reason"] else "") + (f"（{c2a['why']}）" if c2a["why"] else "")
    steps = None if c2a["ln_steps_star"] is None else math.exp(c2a["ln_steps_star"])
    tokens = None if c2a["ln_T_star"] is None else math.exp(c2a["ln_T_star"])
    time = (ct["outcome"] if ct["outcome"] != OUT else
            f"{num_text(ct['T_time_s'])} {iv_text(ct['interval'], 'lo_s', 'hi_s')}"
            + ("（外挿）" if ct["extrapolated"] else ""))
    cost = ((ct["cost_reason"] or "-") if ct["cost_s"] is None
            else f"{num_text(ct['cost_s'])}（{num_text(ct['cost_share'], 4)}）")
    nag = (ng["outcome"] if ng["outcome"] != OUT else
           f"{num_text(ng['N'], 4)}（1−N {num_text(ng['one_minus_N'], 4)}）{iv_text(ng['interval'], digits=4)}")
    marks = "、".join(sorted(set(ct["marks"] + ng["marks"]))) or "-"
    return [unit, word, num_text(steps), num_text(tokens), time, cost, nag, ct["draws"] or "-", marks, eight_text(t8)]


def canonical_lines(c):
    """The canonical copy of 2a and the way taken (secs. 4, 5; readings 21-24), with no value."""
    if c["kind"] == "out/":
        return ["2aの正本：out/（--judge-shaの4つのファイルのSHA-256と、run()の結果が一致）"]
    cmp = c["compare"]
    head = "2aの正本：out_ref/（--judge-shaの3つのファイルのSHA-256が一致）。付録A.3の照らし（" + COMPARE_FILE + "）："
    if cmp["run_error"] is not None:
        head += f"run()が止まった（{cmp['run_error']}）ので合わない"
    elif cmp["agree"]:
        head += "合う"
    else:
        head += f"合わない（違い {cmp['n_differences']}、欄 {'、'.join(cmp['fields'])}）"
    if c["path"] == "main":
        return [head, "  run()の結果で、out/のときと同じにQ1とQ2のすべてを計算した。"]
    return [head, f"  5節の代わりの道：2aの結果に依らない値だけを出す（ほかの欄は「{NOT_SHOWN}」）。"]


def appendix_md(d):
    """Sec. 13's appendix of the times: 8.3 and 8.4 by run, the fixed runs, the probes and updates by unit, the flagged
    intervals' clock and the sensitivity of the first probe's excess."""
    q2 = d["q2"]
    rec, t8, ex, dn = q2["records"], q2["time8"], q2["time_excess"], q2["dn"]
    out = ["", "## 付録の時間の内訳（8.3・8.4節）", "",
           "| run | T_run（秒） | 8枚の計算した時間（秒） | 時計（秒） | 評価と起動（秒） | 推定の秒の合計 | "
           "probe_seconds_median | 評価の秒の合計・回数 | 起動・最初のstep（秒） | probe・使える点・更新 | dn_flag | "
           "1回目の超過（秒） | W（tokens÷steps） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, t in d["times"].items():
        r, e, x = rec["runs"][rid], ex["runs"][rid], dn["runs"][rid]
        tr = num_text(t["T_run_s"]) if t["outcome"] == OUT else t["outcome"]
        clock = num_text(r["clock_s"]) if r["steps_file"] == OUT else r["steps_file"]
        psum = num_text(r["probe_seconds_sum"]) if r["events_file"] == OUT else r["events_file"]
        exc = num_text(e["excess_s"]) if e["outcome"] == OUT else e["outcome"] + (
            f"（probe_seconds_first {num_text(e['probe_seconds_first'])}）" if e["outcome"].startswith(FILE_NONE) else "")
        out.append(f"| {rid} | {tr} | {eight_text(t8['runs'][rid])} | {clock} | {num_text(r['eval_and_start_s'])} | "
                   f"{psum} | {num_text(r['probe_seconds_median'])} | {num_text(r['eval_seconds_total'])}・"
                   f"{plain_text(r['n_evals'])} | {num_text(r['start_seconds'])}・{num_text(r['first_step_seconds'])} | "
                   f"{plain_text(r['n_probes'])}・{plain_text(r['n_usable'])}・{plain_text(r['n_batch_changes'])} | "
                   f"{plain_text(x['dn_flag'])} | {exc} | "
                   f"{num_text(r['W_float']) if r['W_outcome'] == OUT else r['W_outcome']} |")
    out += ["", "### 固定batchのrun（final_train_time_s・elapsed_s）", ""]
    out += [f"- {rid}：{num_text(f['final_train_time_s'])}・{num_text(f['elapsed_s'])}" for rid, f in rec["fixed"].items()]
    out += ["", "### probeと更新の数（単位ごと、Tの順）", ""]
    out += [f"- {u}：" + "；".join(f"T {x['T']}：probe {plain_text(x['n_probes'])}、使える点 {plain_text(x['n_usable'])}、"
                                   f"更新 {plain_text(x['n_batch_changes'])}" for x in xs)
            for u, xs in rec["by_unit"].items()]  # fix 2, H2: a count the ledger lacks is '-'
    out += ["", "### 印のついた区間（写しの印か内挿の欄の印）のSMクロックと電力の中央値", ""]
    for rid, x in dn["runs"].items():
        for iv in x["intervals"]:
            if iv["marked"]:
                c = iv["clock"]
                val = (f"SM {num_text(c['sm_clock_median'])}、電力 {num_text(c['power_median'])}（標本 {c['n_samples']}）"
                       if c["outcome"] == OUT else c["outcome"])
                cm = rec["runs"][rid]["clock_marks"]  # fix 1, G2: the run's gpu_clock.csv premises that failed
                out.append(f"- {rid} B {iv['B']} step {iv['first_step']}〜{iv['last_step']}：写しの印 "
                           f"{flag_text(iv['flag'])}、{interp_text(iv['interp'])}：{val}"
                           + (f"（印 {'、'.join(cm)}）" if cm else ""))
    out += ["", "### probeの1回目の超過を足した到達の時間（構成、点の値、適応の時間の感度）", ""]
    out += [f"- {u}：" + (num_text(c["T_time_s"]) if c["outcome"] == OUT else c["outcome"])
            for u, c in ex["configs"].items()]
    return out


def q2_md(d):
    """Secs. 9-11 and 13 (F5) and the notes of Q2 in table_t4.md."""
    q2 = d["q2"]
    out = ["", "## 較正しないθ（9節、語なし）", ""]
    for role, e in q2["nocal"]["roles"].items():
        if e.get("outcome") == NOT_SHOWN:
            out.append(f"- {role}：{NOT_SHOWN}")
            continue
        for key in ("run", "calibrated"):
            x = e[key]
            w = x["w_over_bstar_0950"]
            out.append(f"- {role}（{key}、{x['label']}）：{x['outcome']}" + ("" if w is None else (
                f"、W {num_text(x['W_float'])}、W÷b*(0950) {num_text(w['point']) if w['point_outcome'] == OUT else w['point_outcome']}、"
                f"区間 {iv_text(w['interval']) if w['interval_outcome'] == OUT else w['interval_outcome']}")))
    out.append(f"- {q2['nocal']['note']}")
    out += ["", "## Dの記述（10節、語なし）", ""]
    for unit, e in q2["d_describe"].items():
        if e["outcome"] != OUT:
            out.append(f"- {unit}：{e['outcome']}")
            continue
        a, dd, b, c, ee = e["a"], e["d"], e["b"], e["c"], e["e"]
        out.append(f"- {unit}（引き {e['draws']}）：(a) 直線のD {d_point_text(a)} {iv_text(a)}；(d) 負ける点を除かないD "
                   f"{d_point_text(dd)} {iv_text(dd)}；(b) Δ_S {delta_text(b['delta_S'])}、Δ_T {delta_text(b['delta_T'])}；"
                   f"(c) 支配（{DOMINANCE}）：点の値で{HOLDS_TEXT[c['holds_point']]}（引きの割合 "
                   f"{num_text(c['share_holds'], 4)}、未定 {c['n_undetermined']}）；(e) "
                   + (f"{ee['pair']}（{ee['how']}）のD {d_point_text(ee)} {iv_text(ee)}" if ee["outcome"] == OUT
                      else ee["outcome"]))
    rp = q2["replicates"]
    out += ["", "## 繰り返しの組（11節、記述）", ""]
    if rp.get("outcome"):
        out.append(f"- {rp['outcome']}")
    for p in rp["pairs"]:
        out.append(f"- {p['level']}：ΔL {num_text(p['dL'])}、Δln steps {num_text(p['dlns'])}、step数の比 "
                   f"{num_text(p['steps_ratio'])}、Wの比 {num_text(p['W_ratio'])}、Δln T_run {num_text(p['dln_T_run'])}、"
                   f"Bの列の違い {num_text(p['B_diff_integral'])}")
    for key, name in (("sigma_hat_time", "σ̂_time"), ("sigma_hat_lnW", "σ̂_lnW"), ("time_over_steps", "σ̂_time÷σ̂_steps")):
        x = rp.get(key)
        if isinstance(x, dict):
            out.append(f"- {name}：" + (num_text(x["value"]) if x["outcome"] == OUT else x["outcome"]))
    out += ["", "## 図F5（13節）", ""] + [f"- {x}" for x in q2["f5"]["notes"]]
    out += ["", "## Q2の注", ""] + [f"- {x}" for x in T4_NOTES_Q2]
    return out


def table_md(res, d, meta):
    c2a = d["configs_2a"] if "configs_2a" in d else configs_2a(res)
    q2 = d["q2"]
    out = ["# 表T4：流れM 段階3（spec 11-4d-2b）", "",
           f"- 2aの正本：{meta['judge']['kind']}、manifest.jsonのSHA-256 {meta['snapshot']['manifest_sha256']}",
           f"- 計算の環境：numpy {meta['environment']['numpy']}、Python {meta['environment']['python']}、"
           f"{meta['environment']['platform']}、{meta['environment']['machine']}、HEAD {meta['environment']['head']}",
           "- 範囲：Q1とQ2。作っていない項目（Q3）はdescribe.jsonのnot_implemented。"]
    out += [f"- {x}" for x in canonical_lines(q2["canonical"])]
    out += ["", "## 適応と単純な増加（方式×水準）", "",
            "| 構成 | 2aの判定（写し） | steps* | T*（tokens） | 1枚の計算した時間（秒）〔区間〕 | 推定のコスト（秒、割合） | "
            "長沼らのN〔区間〕 | 引き | 印 | 8枚の計算した時間（秒、幅） |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for role in P.CONFIG_ROLES:
        for level in J.LEVELS:
            unit = f"{role}_mu{level}"
            out.append("| " + " | ".join(config_t4(unit, c2a[unit], d["ctime"][unit], d["naga"][unit],
                                                  q2["time8"]["configs"][unit])) + " |")
    out += ["", "## 固定batch（1枚と8枚の計算した時間）", "",
            "| 水準 | batch | K* | tokens | 1枚の計算した時間（秒）〔区間〕 | 8枚の計算した時間（秒、幅） |", "|---|---|---|---|---|---|"]
    for unit, f in d["fixed"].items():
        lv = unit.split("_mu")[1].split("_B")[0]
        f8 = q2["time8"]["fixed"][unit]
        e8 = range_text(f8["lo_s"], f8["hi_s"]) if f8["outcome"] == OUT else f8["outcome"]
        if f["outcome"] != OUT:
            out.append(f"| {lv} | {f['batch']} | - | - | {f['outcome']} | {e8} |")
        else:
            out.append(f"| {lv} | {f['batch']} | {num_text(f['K_star'])} | {num_text(f['batch'] * f['K_star'])} | "
                       f"{num_text(f['T_fix_s'])} {iv_text(f['interval'], 'lo_s', 'hi_s')} | {e8} |")
    for level, f in d["fastest"].items():
        f8 = q2["time8"]["fastest"][level]
        e8 = (f"{range_text(f8['lo_s'], f8['hi_s'])}（下端 B {f8['batch_lo']}、上端 B {f8['batch_hi']}）"
              if f8["outcome"] == OUT else f8["outcome"])
        out.append(f"| {level} | 最速の点 | - | - | " + (f["outcome"] if f["outcome"] != OUT else
                   f"B {f['batch_point']}：{num_text(f['T_s'])} {iv_text(f['interval'], 'lo_s', 'hi_s')}") + f" | {e8} |")
    out += ["", "## 副のq（6節）", ""] + [f"- {q_line(k, q)}" for k, q in d["q"].items()]
    if d["q_conclusion"]["counts"] is not None:
        out.append(f"- {q_conclusion_line(d['q_conclusion'])}")
    out += ["- 言えないこと："] + [f"  - {s}" for s in Q_STATEMENTS]
    out += ["", "## 注", ""] + [f"- {x}" for x in T4_NOTES] + [
        f"- 引きの「0013」「0013_made_by_2b」は{DRAWS_0013}の引き、「main_made_by_2b」「0013_made_by_2b」は2aが引きを作らなかった"
        "場合(a)の構成で2bが2aの関数で作った引き（5節）。"]
    out += appendix_md(d) + q2_md(d)
    return "\n".join(out) + "\n"


def csv_text(columns, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow(["" if r.get(c) is None else (repr(r[c]) if isinstance(r[c], float) else
                                                  ";".join(r[c]) if isinstance(r[c], list) else r[c]) for c in columns])
    return buf.getvalue()


T4_COLUMNS = ("kind", "level", "unit", "outcome_2a", "word_2a", "reason_2a", "why_2a", "steps_star", "T_star_tokens",
              "time_outcome", "T_time_s", "T_time_lo_s", "T_time_hi_s", "time_n_undetermined", "extrapolated", "cost_s",
              "cost_share", "naganuma_outcome", "N", "one_minus_N", "N_lo", "N_hi", "N_n_undetermined", "draws",
              "marks", "batch", "K_star", "tokens", "eight_outcome", "eight_lo_s", "eight_hi_s", "eight_train_lo_s",
              "eight_train_hi_s", "eight_probe_lo_s", "eight_probe_hi_s", "eight_batch_lo", "eight_batch_hi")


def eight_cols(t):
    return dict(eight_outcome=t["outcome"], **{f"eight_{p}": t.get(p) for p in PARTS8},
                eight_batch_lo=t.get("batch_lo"), eight_batch_hi=t.get("batch_hi"))


def table_csv(res, d):
    c2a, rows = d["configs_2a"] if "configs_2a" in d else configs_2a(res), []
    t8 = d["q2"]["time8"]
    for role in P.CONFIG_ROLES:
        for level in J.LEVELS:
            unit = f"{role}_mu{level}"
            a, ct, ng = c2a[unit], d["ctime"][unit], d["naga"][unit]
            iv, niv = ct["interval"] or {}, ng["interval"] or {}
            rows.append(dict(kind="config", level=level, unit=unit, outcome_2a=a["outcome"], word_2a=a["word"],
                             reason_2a=a["reason"], why_2a=a["why"],
                             steps_star=None if a["ln_steps_star"] is None else math.exp(a["ln_steps_star"]),
                             T_star_tokens=None if a["ln_T_star"] is None else math.exp(a["ln_T_star"]),
                             time_outcome=ct["outcome"], T_time_s=ct["T_time_s"], T_time_lo_s=iv.get("lo_s"),
                             T_time_hi_s=iv.get("hi_s"), time_n_undetermined=iv.get("n_undetermined"),
                             extrapolated=ct["extrapolated"], cost_s=ct["cost_s"], cost_share=ct["cost_share"],
                             naganuma_outcome=ng["outcome"], N=ng["N"], one_minus_N=ng["one_minus_N"],
                             N_lo=niv.get("lo"), N_hi=niv.get("hi"), N_n_undetermined=niv.get("n_undetermined"),
                             draws=ct["draws"], marks=sorted(set(ct["marks"] + ng["marks"])),
                             **eight_cols(t8["configs"][unit])))
    for unit, f in d["fixed"].items():
        iv = f["interval"] or {}
        rows.append(dict(kind="fixed", level=unit.split("_mu")[1].split("_B")[0], unit=unit, batch=f["batch"],
                         K_star=f["K_star"], tokens=None if f["K_star"] is None else f["batch"] * f["K_star"],
                         time_outcome=f["outcome"], T_time_s=f["T_fix_s"], T_time_lo_s=iv.get("lo_s"),
                         T_time_hi_s=iv.get("hi_s"), time_n_undetermined=iv.get("n_undetermined"),
                         **eight_cols(t8["fixed"][unit])))
    for level, f in d["fastest"].items():
        iv = f["interval"] or {}
        rows.append(dict(kind="fastest", level=level, unit=f"fixed_mu{level}", batch=f["batch_point"],
                         time_outcome=f["outcome"], T_time_s=f["T_s"], T_time_lo_s=iv.get("lo_s"),
                         T_time_hi_s=iv.get("hi_s"), time_n_undetermined=iv.get("n_undetermined"),
                         **eight_cols(t8["fastest"][level])))
    return csv_text(T4_COLUMNS, rows)


Q_COLUMNS = ("key", "outcome", "word", "reason", "W_float", "W_base_float", "W_ratio", "rho_point", "R_point", "lo",
             "hi", "n_undetermined", "marks")


def q_csv(d):
    rows = []
    for key, q in d["q"].items():
        iv = q["interval"] or {}
        rows.append(dict(key=key, outcome=q["outcome"], word=q["word"], reason=q["reason"], W_float=q.get("W_float"),
                         W_base_float=q.get("W_base_float"), W_ratio=q.get("W_ratio"), rho_point=q["rho_point"],
                         R_point=q["R_point"], lo=jvalue(iv.get("lo")), hi=jvalue(iv.get("hi")),
                         n_undetermined=iv.get("n_undetermined"), marks=q["marks"]))
    return csv_text(Q_COLUMNS, rows)


RUN_COLUMNS = ("run_id", "role", "level", "T", "T_run_s", "train_s", "probe_s", "probe_share", "n_probes_rule",
               "n_probes_ledger", "extrapolated_step_s", "marks", "outcome", "reason",
               # Q2: 8.2 (the 8-card time), 8.3 (the records), 8.4 (dn and the first probe's excess)
               "eight_outcome", "eight_lo_s", "eight_hi_s", "eight_train_lo_s", "eight_train_hi_s", "eight_probe_lo_s",
               "eight_probe_hi_s", "W_float", "elapsed_s", "steps_file", "clock_s", "eval_and_start_s", "events_file",
               "probe_seconds_sum", "n_probe_step_lines", "probe_seconds_median", "eval_seconds_total", "n_evals",
               "start_seconds", "first_step_seconds", "n_probes", "n_usable", "n_batch_changes", "invalid",
               "calibration", "dn_outcome", "dn_flag", "n_intervals", "n_flagged", "n_interp_flagged", "clock_file",
               "excess_outcome", "excess_s", "first_probe_seconds", "c_s", "B_probe1", "probe_seconds_first",
               # fix 1, G2 (reading 46): gpu_clock.csv's two premises
               "clock_rows_per_second_max", "clock_first_sample_offset_s", "clock_marks")


def runs_csv(d):
    q2, rows = d["q2"], []
    for rid, t in d["times"].items():
        r, x, e = q2["records"]["runs"][rid], q2["dn"]["runs"][rid], q2["time_excess"]["runs"][rid]
        ivs = x["intervals"]
        rows.append(dict(t, run_id=rid, **eight_cols(q2["time8"]["runs"][rid]),
                         **{k: r.get(k) for k in ("W_float", "elapsed_s", "steps_file", "clock_s", "eval_and_start_s",
                                                  "events_file", "probe_seconds_sum", "n_probe_step_lines",
                                                  "invalid", "calibration", "clock_rows_per_second_max",
                                                  "clock_first_sample_offset_s", "clock_marks") + LEDGER_8_3},
                         dn_outcome=x["outcome"], dn_flag=x["dn_flag"], n_intervals=len(ivs),
                         n_flagged=sum(iv["flag"] is True for iv in ivs),
                         n_interp_flagged=sum((iv["interp"] or {}).get("flag") is True for iv in ivs),
                         clock_file=x["clock_file"], excess_outcome=e["outcome"],
                         **{k: e[k] for k in ("excess_s", "first_probe_seconds", "c_s", "B_probe1",
                                              "probe_seconds_first")}))
    return csv_text(RUN_COLUMNS, rows)


DN_COLUMNS = ("run_id", "role", "level", "dn_flag", "B", "first_step", "last_step", "n_steps", "n_kept", "median_s",
              "t_table_s", "rel_diff", "flag", "interp_t_s", "interp_extrapolated", "interp_rel_diff", "interp_flag",
              "marked", "clock_outcome", "n_samples", "sm_clock_median", "power_median")


def dn_csv(d):
    """Sec. 14's dn_intervals.csv: the copy's dn of each run and interval, the interpolated column, the clock of the
    flagged intervals."""
    rows = []
    for rid, x in d["q2"]["dn"]["runs"].items():
        for iv in x["intervals"]:
            it, c = iv["interp"] or {}, iv["clock"] or {}
            rows.append(dict({k: iv[k] for k in ("B", "first_step", "last_step", "n_steps", "n_kept", "median_s",
                                                 "t_table_s", "rel_diff", "flag", "marked")},
                             run_id=rid, role=x["role"], level=x["level"], dn_flag=x["dn_flag"],
                             interp_t_s=it.get("t_s"), interp_extrapolated=it.get("extrapolated"),
                             interp_rel_diff=it.get("rel_diff"), interp_flag=it.get("flag"),
                             clock_outcome=c.get("outcome"), n_samples=c.get("n_samples"),
                             sm_clock_median=c.get("sm_clock_median"), power_median=c.get("power_median")))
    return csv_text(DN_COLUMNS, rows)


def outputs(res, d, meta):
    """The files of out2b/ in memory (name, bytes)."""
    rec = describe_record(res, d, meta)
    files = [("describe.json", json.dumps(jvalue(rec), indent=1, ensure_ascii=False, allow_nan=False) + "\n"),
             ("table_t4.md", table_md(res, d, meta)), ("table_t4.csv", table_csv(res, d)), ("q.csv", q_csv(d)),
             ("time_runs.csv", runs_csv(d)), ("dn_intervals.csv", dn_csv(d)),
             ("f5.csv", csv_text(F5_COLUMNS, d["q2"]["f5_rows"]))]
    files += [(f"f4_{level}.csv", csv_text(F4_COLUMNS, rows)) for level, rows in d["f4"].items()]
    return [(name, text.encode()) for name, text in files]


def write_folder(out, files):
    """Writes the files into a temporary folder beside out (fsync) and renames it to out; never over an existing out
    (as 2a's write_outputs); a failure removes the temporary folder."""
    tmp = out.parent / f".{out.name}.partial-{os.getpid()}-{os.urandom(4).hex()}"
    tmp.mkdir()
    try:
        for name, data in files:
            write_bytes(tmp / name, data)
        if out.exists():  # os.rename would replace an empty folder on POSIX
            raise J.JudgeError(f"{out} exists; it is not overwritten")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def count_out(items, key="outcome"):
    """(出た, the others) of a list of outcomes."""
    got = [x[key] for x in items]
    return sum(o == OUT for o in got), sum(o != OUT for o in got)


def q2_counts(d):
    """For the console: each Q2 section's number of 出た and of the others (計算できない, ファイルなし, 出さない ...)."""
    q2 = d["q2"]
    t8, rec, dn, ex = q2["time8"], q2["records"]["runs"], q2["dn"]["runs"], q2["time_excess"]
    ivs = [iv for x in dn.values() for iv in x["intervals"]]
    clocks = [iv["clock"] for iv in ivs if iv["marked"] and iv["clock"] is not None]
    nocal = [x[key] for x in q2["nocal"]["roles"].values() if x.get("outcome") != NOT_SHOWN
             for key in ("run", "calibrated")]
    rp = q2["replicates"]
    return [
        ("8.2 8枚の計算した時間 run", count_out(t8["runs"].values())), ("8.2 固定の点", count_out(t8["fixed"].values())),
        ("8.2 最速の点", count_out(t8["fastest"].values())), ("8.2 構成", count_out(t8["configs"].values())),
        ("8.3 時計（s3_steps.jsonl）", count_out(rec.values(), "steps_file")),
        ("8.3 推定の秒の合計（cbs_events.jsonl）", count_out(rec.values(), "events_file")),
        ("8.4 Δ_nの表 run", count_out(dn.values())),
        ("8.4 印のついた区間のクロックと電力", count_out(clocks)),
        ("8.4 probeの1回目の超過 run", count_out(ex["runs"].values())),
        ("8.4 probeの1回目の超過 構成", count_out(ex["configs"].values())),
        ("9 較正しないθ（nocalと較正したrun）", (sum(x["outcome"] == OUT for x in nocal),
                                          len(q2["nocal"]["roles"]) * 2 - sum(x["outcome"] == OUT for x in nocal))),
        ("10 Dの記述 構成", count_out(q2["d_describe"].values())),
        ("11 繰り返しの組 σ̂_time・σ̂_lnW", count_out([x for x in (rp.get("sigma_hat_time"), rp.get("sigma_hat_lnW"))
                                                  if isinstance(x, dict)] or [dict(outcome=rp.get("outcome"))] * 2)),
        ("13 図F5 run", count_out(q2["f5"]["runs"].values())),
    ]


def file_none_counts(d):
    """The fields of 8.3 and 8.4 left as ファイルなし, by kind (reading 37): the three files of each run."""
    out = {}
    for kinds in d["q2"]["file_kinds"].values():
        for name, kind in kinds.items():
            if kind is not None:
                out[f"{name}:{kind}"] = out.get(f"{name}:{kind}", 0) + 1
    return dict(sorted(out.items()))


def q2_console(d):
    lines = ["Q2（8.2〜8.4・9〜11・13節）の「出た」と、ほかの数："]
    lines += [f"  {name}：出た {a}、ほか {b}" for name, (a, b) in q2_counts(d)]
    none = file_none_counts(d)
    lines.append("Q2で使わなかった入力（runのファイル、名:種類 本数）：" + ("なし" if not none else "、".join(
        f"{k} {n}" for k, n in none.items())))
    lines += [f"  {k}：{FILE_KINDS[k]}" for k in sorted({k.split(":")[1] for k in none})]
    skipped = [(rid, x["n_skipped_time"], x["n_skipped_not_number"]) for rid, x in d["q2"]["dn"]["runs"].items()
               if (x["n_skipped_time"] or 0) + (x["n_skipped_not_number"] or 0)]
    lines += [f"  {rid}のgpu_clock.csv：時刻が読めない行 {a}、2列目か4列目が数でない行 {b}（飛ばした）" for rid, a, b in skipped]
    return lines


def console(d, meta, out, files):
    inp, b = d["inp"], meta["bstar"]
    lines = [f"describe（spec 11-4d-2b、{SCOPE}）：{out.parent}"] + canonical_lines(d["q2"]["canonical"])
    lines += [q_line(k, q) for k, q in d["q"].items()]
    if d["q_conclusion"]["counts"] is not None:
        lines.append(q_conclusion_line(d["q_conclusion"]))
    lines.append("qの言えないこと：")
    lines += list(Q_STATEMENTS)
    lines.append("長沼らの指標（N＝steps*÷K*(1/4×)）：")
    for unit, n in d["naga"].items():
        lines.append(f"  {unit}：" + (n["outcome"] if n["outcome"] != OUT else
                                       f"N {num_text(n['N'], 4)}、1−N {num_text(n['one_minus_N'], 4)}、区間 "
                                       f"{iv_text(n['interval'], digits=4)}" + (f"、印 {n['marks']}" if n["marks"]
                                                                                 else "")))
    lines.append("表T4の要約（1枚の計算した時間、秒）：")
    for unit, t in d["ctime"].items():
        lines.append(f"  {unit}：" + (t["outcome"] if t["outcome"] != OUT else
                                       f"{num_text(t['T_time_s'])}、区間 {iv_text(t['interval'], 'lo_s', 'hi_s')}、"
                                       f"推定のコスト {num_text(t['cost_s'])}（割合 {num_text(t['cost_share'], 4)}）"
                                       + (f"、印 {t['marks']}" if t["marks"] else "")))
    for level, f in d["fastest"].items():
        lines.append(f"  固定 {level} の最速の点：" + (f["outcome"] if f["outcome"] != OUT else
                                                   f"B {f['batch_point']}、{num_text(f['T_s'])}、区間 "
                                                   f"{iv_text(f['interval'], 'lo_s', 'hi_s')}"))
    lines += q2_console(d)
    lines.append("使わなかった入力：")
    lines.append("  input2b/：" + ("全体を使った" if inp["used"] else f"全体を使わなかった（{inp['reason']}）"))
    lines += [f"    {rid}：{s['marks']}" for rid, s in d["steps"].items() if s["marks"]]
    lines.append("  b*のJSON：" + ("照らしに合った" if b["json_ok"] else f"使わなかった（{b['json_reason']}）"))
    lines.append("  b*のnpz：" + ("照らしに合った" if b["npz_ok"] else f"使わなかった（{b['npz_reason']}）"))
    lines.append("作っていない項目：" + "；".join(f"{a}（{s}節、{r[:2]}）" for a, s, r in NOT_IMPLEMENTED)
                 + "（Q3は時間が余ったときだけ。describe.jsonのnot_implemented）")
    lines.append(f"out2b：{out}")
    lines += [f"  {name} sha256 {sha_bytes(data)}" for name, data in files]
    return lines


def precheck_lines(d, bstar):
    """Reading 37: fixed words and counts only (no value, run_id, path or file name of a reason)."""
    q2, inp = d["q2"], d["inp"]
    c = q2["canonical"]
    lines = ["describe --precheck（spec 11-4d-2b）：何も書いていない", f"正本：{c['kind']}"]
    if c["kind"] == "out/":
        lines.append("A.3の照らし：照らさない（正本がout/。run()の結果がout/と一致）")
    else:
        cmp = c["compare"]
        lines.append("A.3の照らし：" + (f"合わない（run()の止まり {cmp['run_error']}）" if cmp["run_error"] else
                                     ("合う" if cmp["agree"] else "合わない") + f"（違い {cmp['n_differences']}）"))
    lines.append(f"道：{q2['path']}")
    lines.append(f"b*：json_ok {bstar['json_ok']}、npz_ok {bstar['npz_ok']}、外れの種類 json {bstar['json_kind']}、"
                 f"npz {bstar['npz_kind']}")
    lines.append("input2b/：" + ("使う" if inp["used"] else f"使わない（種類 {inp.get('kind')}）"))
    src = {"dn": 0, "s3_steps.jsonl": 0, None: 0}
    for s in d["steps"].values():
        src[s["source"]] += 1
    lines.append(f"使うrun：{len(d['times'])}")
    lines.append(f"stepの列の出どころ：dn {src['dn']}、s3_steps.jsonl {src['s3_steps.jsonl']}、なし {src[None]}")
    marks = {}
    for rid, t in d["times"].items():
        for m in set(t["marks"]) | set(d["steps"][rid]["problems"]) | set(q2["records"]["runs"][rid]["clock_marks"]):
            marks[m] = marks.get(m, 0) + 1
    for unit in d["ctime"]:
        cm = set(d["ctime"][unit]["marks"]) | set(d["naga"][unit]["marks"]) | set(
            q2["time8"]["configs"][unit].get("marks") or []) | set(q2["d_describe"][unit].get("marks") or [])
        for m in cm:
            marks[m] = marks.get(m, 0) + 1
    lines.append("印（runと構成、名 数）：" + ("なし" if not marks else "、".join(f"{k} {n}" for k, n in sorted(marks.items()))))
    none = file_none_counts(d)
    lines.append("ファイルなし（8.3・8.4、名:種類 数）：" + ("なし" if not none else "、".join(f"{k} {n}" for k, n in none.items())))
    made = sum(c2.get("kind") in ("main_made_by_2b", "0013_made_by_2b") for c2 in d.get("configs", {}).values())
    lines.append(f"2bが作った引きの構成：{made}")
    if q2["path"] == "alternative":  # the ranges alt_runs and compute_alt count
        a = q2["alternative"]
        lines.append(f"代わりの道：t*の後に終わったrun {a['n_after_t_star']}（ledgerでcompleteの写しのrunと固定batchのrun）、"
                     f"無効の印のrun {a['n_invalid']}（t*までに終わった写しのrunと固定batchのrun）、"
                     f"較正のrun {a['n_calibration']}（t*までに終わった写しのrun）、"
                     f"end_timeが読めないrun {len(a['end_time_unreadable'])}（ledgerでcompleteの写しのrunと固定batchのrun）")
    return lines


def describe(snapshot_dir, judge_sha, bstar_npz, now=None, numpy_version=None, porcelain=None, head=None,
             repo_root=None, s2_plan_sha256=None, bstar_json=None, bstar_json_sha256=None, bstar_npz_sha256=None,
             precheck=False, compare_file=None):
    """The command describe in the order of the Q1 request's step 6, with the Q2 request's readings 21-24 and 37.
    Returns (out2b, the files, the console lines); JudgeError (nothing written) if refused or stopped. precheck: the
    same in memory, nothing written, the lines of precheck_lines. The keyword arguments after bstar_npz other than
    precheck replace the system's clock and the constants in the tests only (no argument of the command line)."""
    now = now or datetime.now(timezone.utc)
    if not now > J.T_STAR:
        raise J.JudgeError(f"it is {now.isoformat()}, not after t* {J.T_STAR_TEXT}: nothing is read")
    version = np.__version__ if numpy_version is None else numpy_version
    if version != J.NUMPY_VERSION:
        raise J.JudgeError(f"numpy is {version}, not {J.NUMPY_VERSION} (sec. 2)")
    porcelain = J.git("status", "--porcelain") if porcelain is None else porcelain
    if porcelain.strip():
        raise J.JudgeError("the working tree is not clean (git status --porcelain is not empty)")
    head = head or J.git("rev-parse", "HEAD").strip()
    snap = Path(snapshot_dir)
    man = J.read_json_file(snap / "manifest.json", "manifest.json")
    if not isinstance(man, dict) or man.get("schema") != J.SNAPSHOT_SCHEMA:
        raise J.JudgeError(f"{snap} is not a copy of 2a's snapshot (manifest.json's schema is not "
                           f"{J.SNAPSHOT_SCHEMA!r})")
    if not J.utc_time(man.get("snapshot_time_utc"), "the snapshot's time") > J.T_STAR:
        raise J.JudgeError(f"the snapshot was taken at {man.get('snapshot_time_utc')}, not after t*")
    out = snap / OUT2B
    if out.exists():
        raise J.JudgeError(f"{out} exists; it is not overwritten")
    judge = read_judge_sha(judge_sha, snap)
    repo = J.REPO if repo_root is None else Path(repo_root)
    s2_sha = P.S2_PLAN_SHA256 if s2_plan_sha256 is None else s2_plan_sha256
    canonical = dict(judge, check=None, compare=None, path="main")
    if judge["kind"] == "out/":
        res = J.run(snap, repo, s2_sha)
        check_canonical(snap, res)
        canonical["check"] = "run()の結果がout/summary.jsonとout/draws.npzに一致"
    else:  # readings 22-24: out/ is not read
        res, run_error = None, None
        try:
            res = J.run(snap, repo, s2_sha)
        except RUN_STOPS as e:
            run_error = type(e).__name__
        canonical["compare"] = check_ref(snap, res, run_error,
                                         TOOL_REPO / COMPARE_FILE if compare_file is None else Path(compare_file))
        canonical["path"] = "main" if canonical["compare"]["agree"] else "alternative"
    recs = {r["run_id"]: r for r in L.load_runs(snap / "input" / "ledger")}
    inp = read_input2b(snap)
    bstar = read_bstar(repo / BSTAR_JSON_FILE if bstar_json is None else bstar_json,
                       BSTAR_JSON_SHA256 if bstar_json_sha256 is None else bstar_json_sha256, bstar_npz,
                       BSTAR_NPZ_SHA256 if bstar_npz_sha256 is None else bstar_npz_sha256, s2_sha)
    if canonical["path"] == "main":
        d = compute(res, recs, inp, bstar, snap)
        d["q2"] = compute_q2(res, recs, d, bstar)
        d["q2"]["f5"]["after_t_star"] = None
    else:
        d = compute_alt(recs, inp, snap, repo, canonical)
        d["q2"]["f5"]["after_t_star"] = d["q2"]["alternative"]["after_t_star"]
    d["q2"]["canonical"] = dict(canonical, alternative=d["q2"].get("alternative"))
    meta = dict(describe_time_utc=now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), t_star=J.T_STAR_TEXT,
                environment=dict(numpy=version, python=platform.python_version(), platform=platform.platform(),
                                 machine=platform.machine(), head=head),
                snapshot=dict(path=str(snap), manifest_sha256=J.sha256_file(snap / "manifest.json"),
                              snapshot_time_utc=man["snapshot_time_utc"], tools_head=man.get("tools_head")),
                judge=judge, s2_plan_sha256=s2_sha,
                bstar={k: v for k, v in bstar.items() if k in ("json_path", "json_sha256", "json_ok", "json_reason",
                                                               "json_versions", "npz_path", "npz_sha256", "npz_ok",
                                                               "npz_reason", "npz_numpy_version")})
    files = outputs(res, d, meta)
    if precheck:
        return None, files, precheck_lines(d, bstar)
    write_folder(out, files)
    return out, files, console(d, meta, out, files)



# ============================================================================= figures (sec. 13: F4 and F5)

def read_f4(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return None if x in (None, "") else float(x)


def draw_f4(Figure, level, rows, path_pdf, path_png):
    """One figure F4 (sec. 13): Anvil's curve and points (open: losing points), Fieller's segments, the notes of the
    batches without K*, Bridges-2's curve dotted, the points P with their crosses (0.0013 only: another marker).
    matplotlib's Figure without pyplot, so no backend or figure is left in matplotlib's global state."""
    fig = Figure(figsize=(7.5, 6.0))
    ax = fig.subplots()
    get = {k: [r for r in rows if r["kind"] == k] for k in {r["kind"] for r in rows}}
    xy = get.get("anvil_curve", [])
    if xy:
        ax.plot([fnum(r["x_tokens"]) for r in xy], [fnum(r["y_steps"]) for r in xy], "-", color="C0",
                label="Anvil fixed batch (curve of D)")
    for r in get.get("anvil_point", []):
        ax.plot(fnum(r["x_tokens"]), fnum(r["y_steps"]), "o", color="C0", mfc="white" if r["open"] == "1" else "C0")
    for r in get.get("anvil_fieller", []):
        ax.plot([fnum(r["x_lo"]), fnum(r["x_hi"])], [fnum(r["y_lo"]), fnum(r["y_hi"])], "-", color="C0", lw=0.8)
    xy = get.get("bridges2_curve", [])
    if xy:
        ax.plot([fnum(r["x_tokens"]) for r in xy], [fnum(r["y_steps"]) for r in xy], ":", color="C7",
                label="Bridges-2 (stage 2 point values)")
    for r in get.get("bridges2_point", []):
        ax.plot(fnum(r["x_tokens"]), fnum(r["y_steps"]), "s", color="C7", ms=4,
                mfc="white" if r["open"] == "1" else "C7")
    colors = {"adapt_up": "C3", "adapt_s1": "C2", "simple": "C1"}
    for r in get.get("P", []):
        role = r["label"].split("_mu")[0]
        x, y = fnum(r["x_tokens"]), fnum(r["y_steps"])
        if r["x_lo"] and r["x_hi"]:
            ax.plot([fnum(r["x_lo"]), fnum(r["x_hi"])], [y, y], "-", color=colors[role], lw=1)
        if r["y_lo"] and r["y_hi"]:
            ax.plot([x, x], [fnum(r["y_lo"]), fnum(r["y_hi"])], "-", color=colors[role], lw=1)
        ax.plot(x, y, "D" if r["marker"] == "0013" else "*", color=colors[role], ms=8,
                label=f"{role}" + (" (0.0013 only)" if r["marker"] == "0013" else ""))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tokens to 3.28")
    ax.set_ylabel("steps to 3.28")
    ax.set_title(f"F4 level {level}")
    ax.legend(fontsize=7, loc="upper right")
    notes = [f"{r['label']} {r['note']}" if r["label"] else r["note"] for r in rows if r["kind"] in F4_NOTE_KINDS]
    fig.text(0.01, 0.01, "\n".join(notes), fontsize=6, va="bottom")
    fig.subplots_adjust(bottom=0.12 + 0.02 * len(notes))
    fig.savefig(path_pdf)
    fig.savefig(path_png, dpi=150)


F4_NOTE_KINDS = ("anvil_not_a_point", "anvil_curve_none", "bridges2_none", "bridges2_curve_none",
                 "P_not_drawn", "note")
CJK_FONTS = ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans CJK JP", "IPAexGothic")


def cjk_font(matplotlib):
    """A font with Japanese glyphs for the notes, if the machine has one (None: matplotlib's default)."""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((name for name in CJK_FONTS if name in have), None)


F5_TICKS = (65536, 131072, 262144, 524288, 1048576, 2097152)
F5_TICK_TEXT = ("1/8×", "1/4×", "1/2×", "1×", "2×", "4×")
F5_STYLE = {"solid": "-", "dashed": "--", "dotted": ":"}
# Sec. 13's y (batch, tokens, log) with ticks in units of 1x: the axis names 1x's tokens, taken from the ticks
F5_YLABEL = f"batch (tokens, log; 1× = {F5_TICKS[F5_TICK_TEXT.index('1×')]:,})"


def draw_f5(Figure, rows, rec, path_pdf, path_png):
    """Figure F5 (sec. 13, reading 35): one panel per level (rows) and configuration (columns), each run's batch over
    the consumed tokens (constant on each step), y in log; the estimates are not drawn (H11). Each run is labelled with
    its run_id without the group's prefix; the notes of describe.json's f5 at the bottom. matplotlib's Figure without
    pyplot."""
    fig = Figure(figsize=(11.0, 9.0))
    axes = fig.subplots(len(J.LEVELS), len(P.CONFIG_ROLES), sharex=True, sharey=True, squeeze=False)
    runs = {}
    for r in rows:
        runs.setdefault((r["level"], r["role"], r["run_id"]), []).append(r)
    for i, level in enumerate(J.LEVELS):
        for j, role in enumerate(P.CONFIG_ROLES):
            ax = axes[i][j]
            for (lv, rl, rid), segs in runs.items():
                if (lv, rl) != (level, role):
                    continue
                xs, ys = [], []
                for s in sorted(segs, key=lambda s: int(s["first_step"])):
                    xs += [int(s["read_start"]) / 1e9, int(s["read_end"]) / 1e9]
                    ys += [int(s["B"]), int(s["B"])]
                ax.plot(xs, ys, F5_STYLE.get(segs[0]["line"], "-"), lw=0.9,
                        label=rid[len(L.GROUP) + 1:] if rid.startswith(L.GROUP + "_") else rid)
            ax.set_yscale("log", base=2)
            ax.set_yticks(F5_TICKS)
            ax.set_yticklabels(F5_TICK_TEXT)
            ax.set_title(f"{role} level {level}", fontsize=8)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=4, loc="lower right")
            if i == len(J.LEVELS) - 1:
                ax.set_xlabel("consumed tokens (1e9)", fontsize=7)
            if j == 0:
                ax.set_ylabel(F5_YLABEL, fontsize=7)
            ax.tick_params(labelsize=6)
    notes = list(rec.get("notes") or [])
    notes += [f"{m['label']}：描くrunがない（{'；'.join(m['why']) or 'runがない'}）" for m in rec.get("missing") or []]
    notes += [f"{rid}：描かない（{x['outcome']}）" for rid, x in (rec.get("runs") or {}).items() if x["outcome"] != OUT]
    fig.text(0.01, 0.005, "\n".join(notes), fontsize=6, va="bottom")
    fig.subplots_adjust(bottom=0.08 + 0.015 * len(notes), hspace=0.35)
    fig.savefig(path_pdf)
    fig.savefig(path_png, dpi=150)


def figures(snapshot_dir, now=None, porcelain=None, head=None):
    """The command figures: the guards of describe, then F4 of each level and F5 from out2b/ only, into a new
    fig2b_<UTC>/ (through a temporary folder) with figures.json. On sec. 5's other way describe writes no
    f4_<level>.csv: F4 is not drawn and figures.json says so (reading 24). Returns the folder."""
    now = now or datetime.now(timezone.utc)
    if not now > J.T_STAR:
        raise J.JudgeError(f"it is {now.isoformat()}, not after t* {J.T_STAR_TEXT}: nothing is read")
    porcelain = J.git("status", "--porcelain") if porcelain is None else porcelain
    if porcelain.strip():
        raise J.JudgeError("the working tree is not clean (git status --porcelain is not empty)")
    head = head or J.git("rev-parse", "HEAD").strip()
    snap = Path(snapshot_dir)
    src = snap / OUT2B
    if not src.is_dir():
        raise J.JudgeError(f"{src} is not there: run describe first")
    rec = J.read_json_file(src / "describe.json", "out2b/describe.json")
    if not isinstance(rec, dict) or rec.get("schema") != DESCRIBE_SCHEMA:
        raise J.JudgeError(f"out2b/describe.json's schema is not {DESCRIBE_SCHEMA!r}")
    alternative = (rec.get("canonical") or {}).get("path") == "alternative"
    levels = [lv for lv in J.LEVELS if (src / f"f4_{lv}.csv").is_file()]
    if not levels and not alternative:
        raise J.JudgeError("out2b/ has no f4_<level>.csv")
    read = {"out2b/describe.json": J.sha256_file(src / "describe.json")}
    data = {}
    for lv in levels:
        read[f"out2b/f4_{lv}.csv"] = J.sha256_file(src / f"f4_{lv}.csv")
        data[lv] = read_f4(src / f"f4_{lv}.csv")
    f5 = (src / "f5.csv").is_file()
    if f5:
        read["out2b/f5.csv"] = J.sha256_file(src / "f5.csv")
        f5_rows = read_f4(src / "f5.csv")
    not_drawn = []
    if not levels:
        not_drawn.append(dict(item="図F4", section="13", reason=f"f4_<水準>.csvがない（{NOT_SHOWN}。読み24）"))
    if not f5:
        not_drawn.append(dict(item="図F5", section="13", reason="out2b/にf5.csvがない"))
    out = snap / f"fig2b_{now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if out.exists():
        raise J.JudgeError(f"{out} exists; a figure folder is never overwritten")
    import matplotlib
    from matplotlib.figure import Figure
    font = cjk_font(matplotlib)
    tmp = snap / f".{out.name}.partial-{os.getpid()}-{os.urandom(4).hex()}"
    tmp.mkdir()
    try:
        # the font only while drawing: rcParams are matplotlib's global state (other figures in the process)
        with matplotlib.rc_context({"font.family": [font, "DejaVu Sans"]} if font else {}):
            for lv in levels:
                draw_f4(Figure, lv, data[lv], tmp / f"f4_{lv}.pdf", tmp / f"f4_{lv}.png")
            if f5:
                draw_f5(Figure, f5_rows, rec.get("f5") or {}, tmp / "f5.pdf", tmp / "f5.png")
        drawn = [f"f4_{lv}.{ext}" for lv in levels for ext in ("pdf", "png")] + (["f5.pdf", "f5.png"] if f5 else [])
        meta = dict(schema="track3_muonh_s3_describe figures v1",
                    figures_time_utc=now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), head=head,
                    matplotlib=matplotlib.__version__, font=font, read=read, drawn=drawn, not_drawn=not_drawn)
        write_bytes(tmp / "figures.json", (json.dumps(meta, indent=1, ensure_ascii=False) + "\n").encode())
        if out.exists():
            raise J.JudgeError(f"{out} exists; a figure folder is never overwritten")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("copy-open")
    p.add_argument("snapshot_dir", nargs="?")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--ledger-dir")
    pd = sub.add_parser("describe")
    pd.add_argument("snapshot_dir")
    pd.add_argument("--judge-sha", required=True)
    pd.add_argument("--bstar-npz", required=True)
    pd.add_argument("--precheck", action="store_true",
                    help="do describe's checks and computation in memory, write nothing (no out2b/, no temporary "
                         "folder) and print fixed words and counts only. It calls 2a's run(): on the real copy only "
                         "after todo9's t* procedure 2 (vi), right before describe, never before the push of 2 (iv)")
    pf = sub.add_parser("figures")
    pf.add_argument("snapshot_dir")
    args = ap.parse_args(argv)
    # a <snapshot dir> that is no folder is an error of the command line (nothing is read)
    if args.cmd in ("describe", "figures") and not Path(args.snapshot_dir).is_dir():
        (pd if args.cmd == "describe" else pf).error(f"{args.snapshot_dir} is not a folder")
    if args.cmd == "copy-open" and (args.dry != (args.ledger_dir is not None)
                                    or args.dry == (args.snapshot_dir is not None)):
        p.error("give <snapshot dir>, or --dry --ledger-dir <dir> (sec. 4)")
    try:
        if args.cmd == "describe":
            _, _, lines = describe(args.snapshot_dir, args.judge_sha, args.bstar_npz, precheck=args.precheck)
            print("\n".join(lines))
        elif args.cmd == "figures":
            print(f"figures: {figures(args.snapshot_dir)}")
        elif args.dry:
            n, counts = dry(args.ledger_dir)
            print("\n".join(dry_lines(args.ledger_dir, n, counts)))
        else:
            out, manifest, sha = copy_open(args.snapshot_dir)
            print("\n".join(copy_lines(out, manifest, sha)))
    except (J.JudgeError, J.LedgerError, P.PlanError, J.TP.PlanError, OSError, ValueError, KeyError, TypeError,
            subprocess.CalledProcessError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
