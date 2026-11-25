"""exp03 stream M stage 3, the descriptions after t* (spec 11-4d-2b, todo/todo9.md stage 3): the tools beside the
judgment's core (scripts/track3_muonh_s3_judge.py, spec 11-4d-2a). Spec sec. 2 has three commands; this file has the
first one, copy-open (describe and figures are added in a later step).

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
No argument changes the time (sec. 2). matplotlib is not imported at the module's level (figures will import it).
Exit codes: 0 done (also with missing files or a failed sacct), 1 refused or stopped (the reason is printed), 2 an error
of the command line.
"""
import argparse
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_judge as J  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("copy-open")
    p.add_argument("snapshot_dir", nargs="?")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--ledger-dir")
    args = ap.parse_args(argv)
    if args.dry != (args.ledger_dir is not None) or args.dry == (args.snapshot_dir is not None):
        p.error("give <snapshot dir>, or --dry --ledger-dir <dir> (sec. 4)")
    try:
        if args.dry:
            n, counts = dry(args.ledger_dir)
            print("\n".join(dry_lines(args.ledger_dir, n, counts)))
        else:
            out, manifest, sha = copy_open(args.snapshot_dir)
            print("\n".join(copy_lines(out, manifest, sha)))
    except (J.JudgeError, J.LedgerError, OSError, ValueError, KeyError, TypeError,
            subprocess.CalledProcessError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
