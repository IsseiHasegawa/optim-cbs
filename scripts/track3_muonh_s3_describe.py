"""exp03 stream M stage 3, the descriptions after t* (spec 11-4d-2b, todo/todo9.md stage 3): the tools beside the
judgment's core (scripts/track3_muonh_s3_judge.py, spec 11-4d-2a). Spec sec. 2 has three commands. This file has
copy-open, and describe and figures for the part Q1 of sec. 2 (Q2 and Q3 are listed in describe.json's not_implemented).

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
    describe <snapshot dir> --judge-sha <file> --bstar-npz <file>   (Mac, the main working tree, .venv): refused before
              t*, with numpy other than 2.5.3, when the working tree is not clean, when the folder is not 2a's copy or
              was taken before t*, when out2b/ exists, when --judge-sha is not the four files of out/ with their
              SHA-256 (out_ref/ is Q2: refused), and when 2a's run() on the copy does not give out/'s summary.json and
              draws.npz (sec. 5). input2b/ and b* (the committed JSON and the npz) that fail their checks are not used
              and the values that need them are "cannot be computed" with the reason (sec. 4); the rest goes on. Writes
              <snapshot dir>/out2b/ (describe.json, table_t4.md, table_t4.csv, q.csv, time_runs.csv, f4_<level>.csv)
              through a temporary folder renamed last, never over an existing out2b/, and prints the summary.
    figures <snapshot dir>   (Mac, the same): refused before t* and when the working tree is not clean; reads out2b/
              only and draws figure F4 of each level into a new <snapshot dir>/fig2b_<UTC>/ with figures.json.
No argument changes the time, numpy's version or b*'s JSON (sec. 2). matplotlib is imported by figures only.
Exit codes: 0 done (copy-open also with missing files or a failed sacct), 1 refused or stopped (the reason is printed),
2 an error of the command line.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import socket
import stat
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


# ============================================================================= describe (Q1 of sec. 2)

DESCRIBE_SCHEMA = "track3_muonh_s3_describe describe v1"
SCOPE = "Q1"
OUT2B = "out2b"
# Sec. 4: the committed b* JSON (its path and SHA-256 are no argument) and the SHA-256 of the npz given by --bstar-npz
BSTAR_JSON_FILE = "experiments/exp03_track3_baseline/results/todo9_s2_bstar.json"
BSTAR_JSON_SHA256 = "a74720cca631fd4844b3ec9d1c9db37a7f0e3ca2b64e32a44774561ff2d03ee2"
BSTAR_NPZ_SHA256 = "7efcfafcb22695242f4fb7b6f70eeee40bd07fd0a64a9dc3754ad8044dc83b98"
# Sec. 4 and todo9's t* procedure 2 (iv): `shasum -a 256 out/judge.json out/table.md out/draws.npz out/summary.json`
JUDGE_FILES = ("out/judge.json", "out/table.md", "out/draws.npz", "out/summary.json")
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
Q2 = "Q2：3つ目の依頼で作る"
Q3 = "Q3：時間が余ったときだけの項目（仕様2節）で、作っていない"
NOT_IMPLEMENTED = (
    ("8枚の計算した時間（表T4の8枚の列）", "8.2", Q2),
    ("runごとの時計・評価と起動・推定の秒の合計・probeと更新の数の表", "8.3", Q2),
    ("Δ_nの表（dn_intervals.csv）と表にないBの比べ、印のついた区間のSMクロックと電力の中央値、probeの1回目の超過", "8.4", Q2),
    ("較正しないθ", "9", Q2),
    ("Dの記述(a)〜(e)", "10", Q2),
    ("繰り返しの組、σ̂_time、σ̂_lnW", "11", Q2),
    ("図F5（f5.csv）", "13", Q2),
    ("2aの正本がout_ref/のときの道", "5", Q2),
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
    """Sec. 4 and the request's reading 5: lines of `shasum -a 256` (64 hex digits, two spaces, a path relative to the
    copy). Exactly the four files of out/ gives out/; all under out_ref/ is Q2 (refused); anything else is refused, and
    so is a file whose SHA-256 is not the recorded one."""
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
    if paths and all(p.startswith("out_ref/") for p in paths):
        raise J.JudgeError("--judge-sha names out_ref/: 2a's canonical copy is the reference implementation's output, "
                           "and out_ref/の道はまだない (Q2, sec. 5): nothing written")
    if len(paths) != len(JUDGE_FILES) or set(paths) != set(JUDGE_FILES):
        raise J.JudgeError(f"--judge-sha is not the four files {', '.join(JUDGE_FILES)} (or all under out_ref/)")
    for want, rel in recs:
        f = snap / rel
        if not f.is_file() or J.sha256_file(f) != want:
            raise J.JudgeError(f"{rel} is missing or its SHA-256 is not the one recorded in --judge-sha (sec. 4)")
    return dict(kind="out/", files={p: s for s, p in sorted(recs, key=lambda x: x[1])})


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


# ----------------------------------------------------------------------------- input2b/ (sec. 4, 8.0, reading 3)

def read_input2b(snap):
    """input2b/ and its manifest: whether it is used and why not, the files by (run_id, name), the missing ones and the
    runs with a file that changed while copy-open copied it."""
    d = snap / "input2b"
    out = dict(used=False, reason=None, manifest2b_sha256=None, files={}, missing=[], changed=set())
    if not d.exists():
        return dict(out, reason="input2b/がない")
    try:
        raw = (d / "manifest2b.json").read_bytes()
        man = json.loads(raw)
    except (OSError, ValueError):
        return dict(out, reason="manifest2b.jsonが読めない")
    out["manifest2b_sha256"] = sha_bytes(raw)
    if not isinstance(man, dict) or man.get("schema") != INPUT2B_SCHEMA:
        return dict(out, reason=f"manifest2b.jsonのschemaが{INPUT2B_SCHEMA}でない")
    try:
        when = J.utc_time(man.get("copy_open_time_utc"), "copy_open_time_utc")
    except J.JudgeError:
        return dict(out, reason="manifest2b.jsonのcopy_open_time_utcが読めない")
    if not when > J.T_STAR:
        return dict(out, reason="copy-openの時刻がt*以前")
    if man.get("snapshot_manifest_sha256") != J.sha256_file(snap / "manifest.json"):
        return dict(out, reason="snapshot_manifest_sha256が写しのmanifest.jsonのSHA-256と違う")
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
        return dict(out, reason="manifest2b.jsonの形が違う")
    listed = {"input2b/manifest2b.json": None}
    listed.update({f["copy"]: f["sha256"] for f in files})
    if sacct["copy"] is not None:
        listed[sacct["copy"]] = sacct["sha256"]
    inside = d.resolve()
    for rel, want in listed.items():
        path = (snap / rel).resolve()
        if inside not in path.parents or not path.is_file() or (want is not None and J.sha256_file(path) != want):
            return dict(out, reason=f"載っているファイル{rel}がない、またはSHA-256が違う")
    extra = sorted(p.relative_to(snap).as_posix() for p in d.rglob("*")
                   if p.is_file() and p.relative_to(snap).as_posix() not in listed)
    if extra:
        return dict(out, reason=f"manifest2b.jsonに載っていないファイルがある：{extra}")
    return dict(out, used=True, files={(f["run_id"], f["name"]): f for f in files},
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
               levels=None, rho=None, draws=None)
    skip = "b*のJSONの照らしに外れたので照らさない"
    try:
        raw = Path(json_path).read_bytes()
    except OSError as e:
        return dict(out, json_reason=f"b*のJSONがない、または読めない（{type(e).__name__}）", npz_reason=skip)
    out["json_sha256"] = sha_bytes(raw)
    out["json_versions"] = json_versions(raw)  # read before the checks: it tells why one fails
    if out["json_sha256"] != json_sha:
        return dict(out, json_reason=f"b*のJSONのSHA-256が{json_sha[:8]}…でない", npz_reason=skip)
    try:
        levels, rho = bstar_form(json.loads(raw))
    except (ValueError, KeyError, TypeError) as e:
        return dict(out, json_reason=f"b*のJSONの形が違う（{type(e).__name__}: {e}）", npz_reason=skip)
    out.update(json_ok=True, levels=levels, rho=rho)
    try:
        nraw = Path(npz_path).read_bytes()
    except OSError as e:
        return dict(out, npz_reason=f"npzがない、または読めない（{type(e).__name__}）")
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
        return dict(out, npz_reason=f"npzのSHA-256が{npz_sha[:8]}…でない")
    if error is not None:
        return dict(out, npz_reason=f"npzが読めない（{type(error).__name__}）")
    if text("schema") != BS.SCHEMA:
        return dict(out, npz_reason=f"npzのschemaが{BS.SCHEMA}でない")
    if text("plan_sha256") != s2_sha:
        return dict(out, npz_reason="npzのplan_sha256が段階2の計画のJSONのSHA-256でない")
    draws = {}
    for level in J.LEVELS:
        if text(f"mu{level}_points_digest") != levels[level]["digest"]:
            return dict(out, npz_reason=f"npzのmu{level}_points_digestがJSONのpoints_digestでない")
        if text(f"mu{level}_noise_sha256") != levels[level]["noise_sha256"]:
            return dict(out, npz_reason=f"npzのmu{level}_noise_sha256がJSONのnoise_sha256でない")
        a = arrays.get(f"mu{level}_bstar")
        if not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype.kind != "f" or not len(a):
            return dict(out, npz_reason=f"npzのmu{level}_bstarが引きの列でない")
        draws[level] = a.astype(float)
    if len({len(a) for a in draws.values()}) != 1:
        return dict(out, npz_reason="npzの水準の引きの数が違う")
    for level in MAIN_LEVELS_Q:
        with np.errstate(invalid="ignore"):  # 11-3d's nan of 0 x inf is null in its JSON too
            iv = BS.interval(BS.ratio(draws[level], draws[J.BASE_LEVEL]))
        if dict(iv, lo=BS.jnum(iv["lo"]), hi=BS.jnum(iv["hi"])) != rho[level]["interval"]:
            return dict(out, npz_reason=f"npzの引きから作り直したρ_obs({level})の区間がJSONの区間と違う")
    return dict(out, npz_ok=True, draws=draws)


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
        inp = dict(inp, used=False, reason=whole, missing=[])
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
                q=q, q_conclusion=conclusion, steps=steps)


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
    """describe.json: every value and the intermediate ones (secs. 14; readings 6 and 7)."""
    inp = d["inp"]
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
        configs_2a=configs_2a(res),
        steps=d["steps"],
        t4_notes=list(T4_NOTES))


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


def config_t4(unit, c2a, ct, ng):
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
    return [unit, word, num_text(steps), num_text(tokens), time, cost, nag, ct["draws"] or "-", marks, "Q2（未実装）"]


def table_md(res, d, meta):
    c2a = configs_2a(res)
    out = ["# 表T4（Q1の列）：流れM 段階3（spec 11-4d-2b）", "",
           f"- 2aの正本：{meta['judge']['kind']}、manifest.jsonのSHA-256 {meta['snapshot']['manifest_sha256']}",
           f"- 計算の環境：numpy {meta['environment']['numpy']}、Python {meta['environment']['python']}、"
           f"{meta['environment']['platform']}、{meta['environment']['machine']}、HEAD {meta['environment']['head']}",
           "- 範囲：Q1。作っていない項目はdescribe.jsonのnot_implemented（8枚の計算した時間の列はQ2）。", "",
           "## 適応と単純な増加（方式×水準）", "",
           "| 構成 | 2aの判定（写し） | steps* | T*（tokens） | 1枚の計算した時間（秒）〔区間〕 | 推定のコスト（秒、割合） | "
           "長沼らのN〔区間〕 | 引き | 印 | 8枚の計算した時間 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for role in P.CONFIG_ROLES:
        for level in J.LEVELS:
            unit = f"{role}_mu{level}"
            out.append("| " + " | ".join(config_t4(unit, c2a[unit], d["ctime"][unit], d["naga"][unit])) + " |")
    out += ["", "## 固定batch（1枚の計算した時間）", "", "| 水準 | batch | K* | tokens | 1枚の計算した時間（秒）〔区間〕 |",
            "|---|---|---|---|---|"]
    for unit, f in d["fixed"].items():
        lv = unit.split("_mu")[1].split("_B")[0]
        if f["outcome"] != OUT:
            out.append(f"| {lv} | {f['batch']} | - | - | {f['outcome']} |")
        else:
            out.append(f"| {lv} | {f['batch']} | {num_text(f['K_star'])} | {num_text(f['batch'] * f['K_star'])} | "
                       f"{num_text(f['T_fix_s'])} {iv_text(f['interval'], 'lo_s', 'hi_s')} |")
    for level, f in d["fastest"].items():
        out.append(f"| {level} | 最速の点 | - | - | " + (f["outcome"] if f["outcome"] != OUT else
                   f"B {f['batch_point']}：{num_text(f['T_s'])} {iv_text(f['interval'], 'lo_s', 'hi_s')}") + " |")
    out += ["", "## 副のq（6節）", ""] + [f"- {q_line(k, q)}" for k, q in d["q"].items()]
    out += [f"- {q_conclusion_line(d['q_conclusion'])}", "- 言えないこと："] + [f"  - {s}" for s in Q_STATEMENTS]
    out += ["", "## 注", ""] + [f"- {x}" for x in T4_NOTES] + [
        f"- 引きの「0013」「0013_made_by_2b」は{DRAWS_0013}の引き、「main_made_by_2b」「0013_made_by_2b」は2aが引きを作らなかった"
        "場合(a)の構成で2bが2aの関数で作った引き（5節）。"]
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
              "marks", "batch", "K_star", "tokens", "eight_cards")


def table_csv(res, d):
    c2a, rows = configs_2a(res), []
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
                             draws=ct["draws"], marks=sorted(set(ct["marks"] + ng["marks"])), eight_cards="Q2"))
    for unit, f in d["fixed"].items():
        iv = f["interval"] or {}
        rows.append(dict(kind="fixed", level=unit.split("_mu")[1].split("_B")[0], unit=unit, batch=f["batch"],
                         K_star=f["K_star"], tokens=None if f["K_star"] is None else f["batch"] * f["K_star"],
                         time_outcome=f["outcome"], T_time_s=f["T_fix_s"], T_time_lo_s=iv.get("lo_s"),
                         T_time_hi_s=iv.get("hi_s"), time_n_undetermined=iv.get("n_undetermined"), eight_cards="Q2"))
    for level, f in d["fastest"].items():
        iv = f["interval"] or {}
        rows.append(dict(kind="fastest", level=level, unit=f"fixed_mu{level}", batch=f["batch_point"],
                         time_outcome=f["outcome"], T_time_s=f["T_s"], T_time_lo_s=iv.get("lo_s"),
                         T_time_hi_s=iv.get("hi_s"), time_n_undetermined=iv.get("n_undetermined"), eight_cards="Q2"))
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
               "n_probes_ledger", "extrapolated_step_s", "marks", "outcome", "reason")


def runs_csv(d):
    return csv_text(RUN_COLUMNS, [dict(t, run_id=rid) for rid, t in d["times"].items()])


def outputs(res, d, meta):
    """The files of out2b/ in memory (name, bytes)."""
    rec = describe_record(res, d, meta)
    files = [("describe.json", json.dumps(jvalue(rec), indent=1, ensure_ascii=False, allow_nan=False) + "\n"),
             ("table_t4.md", table_md(res, d, meta)), ("table_t4.csv", table_csv(res, d)), ("q.csv", q_csv(d)),
             ("time_runs.csv", runs_csv(d))]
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


def console(d, meta, out, files):
    inp, b = d["inp"], meta["bstar"]
    lines = [f"describe（spec 11-4d-2b、{SCOPE}）：{out.parent}",
             f"2aの正本：{meta['judge']['kind']}（--judge-shaの4つのファイルのSHA-256と、run()の結果が一致）"]
    lines += [q_line(k, q) for k, q in d["q"].items()]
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
    lines.append("使わなかった入力：")
    lines.append("  input2b/：" + ("全体を使った" if inp["used"] else f"全体を使わなかった（{inp['reason']}）"))
    lines += [f"    {rid}：{s['marks']}" for rid, s in d["steps"].items() if s["marks"]]
    lines.append("  b*のJSON：" + ("照らしに合った" if b["json_ok"] else f"使わなかった（{b['json_reason']}）"))
    lines.append("  b*のnpz：" + ("照らしに合った" if b["npz_ok"] else f"使わなかった（{b['npz_reason']}）"))
    lines.append("作っていない項目：" + "；".join(f"{a}（{s}節、{r[:2]}）" for a, s, r in NOT_IMPLEMENTED)
                 + "（Q2は3つ目の依頼で作る。Q3は時間が余ったときだけ。describe.jsonのnot_implemented）")
    lines.append(f"out2b：{out}")
    lines += [f"  {name} sha256 {sha_bytes(data)}" for name, data in files]
    return lines


def describe(snapshot_dir, judge_sha, bstar_npz, now=None, numpy_version=None, porcelain=None, head=None,
             repo_root=None, s2_plan_sha256=None, bstar_json=None, bstar_json_sha256=None, bstar_npz_sha256=None):
    """The command describe in the order of the request's step 6. Returns (out2b, the files, the console lines);
    JudgeError (nothing written) if refused or stopped. The keyword arguments after bstar_npz replace the system's clock
    and the constants in the tests only (no argument of the command line)."""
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
    res = J.run(snap, repo, s2_sha)
    check_canonical(snap, res)
    recs = {r["run_id"]: r for r in L.load_runs(snap / "input" / "ledger")}  # run() has read them
    inp = read_input2b(snap)
    bstar = read_bstar(repo / BSTAR_JSON_FILE if bstar_json is None else bstar_json,
                       BSTAR_JSON_SHA256 if bstar_json_sha256 is None else bstar_json_sha256, bstar_npz,
                       BSTAR_NPZ_SHA256 if bstar_npz_sha256 is None else bstar_npz_sha256, s2_sha)
    d = compute(res, recs, inp, bstar, snap)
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
    write_folder(out, files)
    return out, files, console(d, meta, out, files)


# ============================================================================= figures (sec. 13: F4)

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


def figures(snapshot_dir, now=None, porcelain=None, head=None):
    """The command figures: the guards of describe, then F4 of each level from out2b/ only, into a new fig2b_<UTC>/
    (through a temporary folder) with figures.json. Returns the folder."""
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
    levels = [lv for lv in J.LEVELS if (src / f"f4_{lv}.csv").is_file()]
    if not levels:
        raise J.JudgeError("out2b/ has no f4_<level>.csv")
    read = {"out2b/describe.json": J.sha256_file(src / "describe.json")}
    data = {}
    for lv in levels:
        read[f"out2b/f4_{lv}.csv"] = J.sha256_file(src / f"f4_{lv}.csv")
        data[lv] = read_f4(src / f"f4_{lv}.csv")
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
        meta = dict(schema="track3_muonh_s3_describe figures v1",
                    figures_time_utc=now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), head=head,
                    matplotlib=matplotlib.__version__, font=font, read=read,
                    drawn=[f"f4_{lv}.{ext}" for lv in levels for ext in ("pdf", "png")],
                    not_implemented=[dict(item="図F5", section="13", reason=Q2)])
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
            _, _, lines = describe(args.snapshot_dir, args.judge_sha, args.bstar_npz)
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
