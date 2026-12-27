"""exp07 TODO5's summary (todo/todo5.md, approved 2026-12-26 06:34 EST: 合格基準 1 to 9; the part 15b request of
2026-12-26, sec. 4), from the records on Drive. Reads, never changes a record, and never calls the Drive API; it runs
on the CPU runtime (criteria 4, 6, 7 and 8 load todo5_items, todo5_figa and todo5_figb, so torch, numpy and
matplotlib).

    python -u exp07_todo5_check.py [--root <dir>] [--drive <dir>]

Writes <todo5>/check/todo5_<UTC>.json and .md (a name already there is never written over) and prints the .md. No
value (estimate, analysis, a number of the cost table) goes into the .md or onto the screen; the JSON also holds the
cost numbers. What is not there yet is shown as "まだない"; what cannot be read as "読めない".

The criteria, as the request's sec. 4 reads them:
1 todo/todo5.md's SHA-256 is the approved one and commit c5720ed's commit time (git log) is before todo5's first
  process (the first figA/<UTC>/: its run_record.json's start, else the time of its name); git unreadable: not met.
2 `git diff --name-only c5720ed HEAD`, and the same from c5720ed to each setup record's commit, holds no file
  production uses (todo4_*.py, exp07_group.py, train_exp07.py, exp07_todo4_check.py, notebooks/todo4_colab.ipynb
  and every module these load through _load, transitively) and neither figb_estimate.py nor figb_probe.py.
3 a first check's record.json with passed true.
4 every checkpoint of todo5_items.run_checkpoints of every required run has its .sha256.json with its files (an
  estimate or a non-finite-weights record), the excluded ones are ckpt/pre_resume* only, and there is no consult flag
  checkpoint_excluded or checkpoint_sha_mismatch (a resolved one fails too).
5 each start (a session reading estimate_start, first_check_start or analysis_start) names the cost record of its own
  check, and that record names the start (its process id or output folder) and passed: the required side ok for the
  required processes (the first check's included) and the analyses, the appendix side ok for the appendix processes,
  Drive's usage read and below 350 x 10^9 bytes for all. The totals at the end are not a criterion.
6 Figure A, the newest analysis that exists: exit code 0 (S read again), every same of out/figA_copied.json's
  rule13_recheck true, the two runs of todo5_run the same; when numpy's version (manifest), matplotlib's and torch's
  (run_record.json) and the tool's SHA-256 (manifest tool) are this runtime's and today's files', run again with the
  recorded arguments, --out alone changed to a temporary folder, and manifest.json and every output must have the
  recorded SHA-256; otherwise it is not run again and the differences are reported.
7 Figure B, the newest analysis of scope all that exists, read as 6; before running again, an estimate file of
  estimates/ not in the manifest's inputs means the inputs changed: not run again and not met. When a line3 output
  exists, the all's compare_line3.json passed.
8 todo5_items.check_for_cd with todo5_figa.FOR_CD on the newest Figure A and todo5_figb.FOR_CD_ALL on the newest all.
9 every record of todo5_upload_wandb's setup, first_check, process, figA and figB kinds has wandb_status ok (check/
  left out); no file of drivecheck's (estimates, the analyses' outputs, the first check's files) is new since the last
  drivecheck, and that drivecheck found every file matching and none it could not check here.
Reported as well (not criteria): production's and todo5's units used beside 340, the appendix's beside 50 and each
row's estimate and actual (JSON only), each estimate process's points, seconds, retries and closing, the consult
flags with their notes, the appendix's progress and excluded checkpoints, the first check's seconds, the units lost
outside todo5's sessions and each runtime's numpy, matplotlib and torch versions.

Copied from exp07_todo4_check.py and changed (todo5's records): safe, NOT_YET, UNREADABLE, NONE, fmt, js, lost_outside,
markdown, write_outputs (todo5's name), main.
"""
import argparse
import datetime
import importlib.util
import json
import re
import shutil
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


R5 = _load("todo5_run", "exp07_todo5_run_tool")
TC, C, R1, I4 = R5.TC, R5.C, R5.R1, R5.I4

NOT_YET = "まだない"
UNREADABLE = "読めない"
NONE = "ない"
TODO5_SHA256 = "c54e00b080a976cc054413fe9be71aa3285f6549e141a4116128644d12d50e0f"  # the bytes the user approved
TODO5_COMMIT = "c5720edd7224cf470c8af43fe38dd8efb4a35e69"
FOLDER = "experiments/exp07_colab_abcd"
PRODUCTION_START = ("exp07_group", "train_exp07", "exp07_todo4_check")
CONSULT_LINE = "満たさない基準があるので、図Cの区間の門、図Cのrun、図Dのprobe、副題の測定に進まず、相談する"
_LOAD = re.compile(r'_load\("([A-Za-z0-9_]+)"')


def safe(fn, *args, **kw):
    """Copied from exp07_todo4_check.py: (value, None) or (None, the error's text)."""
    try:
        return fn(*args, **kw), None
    except Exception as e:  # noqa: BLE001 - shown in the summary
        return None, f"{type(e).__name__}: {e}"


def epoch(text):
    return TC.utc_epoch(text)


def name_time(name):
    """The UTC time a folder's name carries (<UTC>[_k])."""
    dt = datetime.datetime.strptime(name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc)
    return C.iso(dt)


def git_out(*args):
    res = TC.git(*args)
    if res.returncode != 0:
        raise C.ToolError(f"git {' '.join(args[:2])} failed: {res.stderr.strip()[-300:]}")
    return res.stdout


# ----------------------------------------------------------------------------- the files, read again

def point_kind(prefix):
    """todo5_run.point_state without its cache: every file read again."""
    prefix = Path(prefix)
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    if not sha_file.is_file():
        return None
    shas = R5.read_json_or_none(sha_file)
    if not isinstance(shas, dict) or not shas:
        return None
    for name, sha in shas.items():
        f = prefix.parent / name
        if not f.is_file() or C.sha256_file(f) != sha:
            return None
    names = set(shas)
    if prefix.name + ".nonfinite.json" in names:
        return "nonfinite_weights"
    return "estimate" if {prefix.name + ".json", prefix.name + ".pt"} <= names else None


# ----------------------------------------------------------------------------- criteria 1 and 2

def first_process(t5):
    """The first figA/<UTC>/: its run_record.json's start, else its name's time."""
    out = []
    for folder in R5.analysis_folders(t5, "figA"):
        rr = R5.read_json_or_none(folder / "run_record.json")
        if rr and rr.get("started_at"):
            out.append(dict(folder=folder.name, at=rr["started_at"], source="run_record.json"))
        else:
            got, _ = safe(name_time, folder.name)
            if got is not None:
                out.append(dict(folder=folder.name, at=got, source="the folder's name"))
    return min(out, key=lambda x: epoch(x["at"])) if out else None


def criterion1(t5):
    sha, err = safe(C.sha256_file, HERE / "todo" / "todo5.md")
    ct, cerr = safe(lambda: git_out("log", "-1", "--format=%cI", TODO5_COMMIT).strip())
    first = first_process(t5)
    before = None if ct is None or first is None else epoch(ct) < epoch(first["at"])
    return dict(passed=sha == TODO5_SHA256 and before is True, todo5_md_sha256=sha or UNREADABLE,
                approved=sha == TODO5_SHA256, commit=TODO5_COMMIT, commit_time=ct or UNREADABLE,
                commit_time_error=cerr or err, first_process=first or NOT_YET, commit_before_first=before)


def production_files():
    """The files production uses: todo4_*.py, exp07_group.py, train_exp07.py, exp07_todo4_check.py and every module
    they load through _load (transitively), notebooks/todo4_colab.ipynb, and figb_estimate.py and figb_probe.py."""
    seen, todo = set(), [p.stem for p in HERE.glob("todo4_*.py")] + list(PRODUCTION_START)
    while todo:
        name = todo.pop()
        path = HERE / f"{name}.py"
        if name in seen or not path.is_file():
            continue
        seen.add(name)
        todo += _LOAD.findall(path.read_text())
    names = {f"{n}.py" for n in seen} | {"figb_estimate.py", "figb_probe.py", "notebooks/todo4_colab.ipynb"}
    return sorted(f"{FOLDER}/{n}" for n in names)


def criterion2(t5):
    prod = set(production_files())

    def bad_of(commit):
        changed = git_out("diff", "--name-only", TODO5_COMMIT, commit).split()
        return sorted(set(changed) & prod)
    head, herr = safe(bad_of, "HEAD")
    commits = sorted({r.get("commit") for r in R5.setup_records(t5) if r.get("commit")})
    per = {}
    for c in commits:
        got, err = safe(bad_of, c)
        per[c] = UNREADABLE if got is None else got
    passed = head is not None and not head and all(isinstance(v, list) and not v for v in per.values())
    return dict(passed=passed, head=UNREADABLE if head is None else head, head_error=herr, setup_commits=per,
                n_production_files=len(prod))


# ----------------------------------------------------------------------------- criteria 3 to 5

def criterion3(t5):
    recs = [(f.name, r) for f, r in R5.first_checks(t5)]
    passed = [n for n, r in recs if r is not None and r.get("passed") is True]
    return dict(passed=bool(passed), passed_records=passed,
                records=[dict(folder=n, record=NOT_YET if r is None else ("passed" if r.get("passed") else "not passed"))
                         for n, r in recs])


def criterion4(st, t5):
    runs, bad = {}, []
    for r in st.required():
        rid = r["run_id"]
        ck = st.checkpoints(rid)
        missing = [c["step"] for c in ck["included"] if point_kind(st.prefix(rid, c["step"])) is None]
        excl = [dict(step=x["step"], file=x["file"], reason=x["reason"]) for x in ck["excluded"]
                if not (isinstance(x["file"], str) and x["file"].startswith("ckpt/pre_resume"))]
        runs[R5.label(r)] = dict(run_id=rid, checkpoints=len(ck["included"]), not_done=missing, excluded_other=excl,
                                 excluded_pre_resume=len(ck["excluded"]) - len(excl))
        if missing or excl:
            bad.append(R5.label(r))
    fl = [p.name for p, f in R5.flags(t5) if f.get("kind") in ("checkpoint_excluded", "checkpoint_sha_mismatch")]
    return dict(passed=bool(runs) and not bad and not fl, runs=runs, runs_not_met=bad, flags=fl)


def starts(t5):
    out = []
    for s in TC.sessions(t5):
        for r in s.get("readings", []):
            if r.get("kind") in R5.CUT_KINDS:
                out.append(dict(session_id=s["session_id"], appendix_session=bool(s.get("appendix")),
                                kind=r["kind"], at=r.get("at"), row=r.get("row"), process_id=r.get("process_id"),
                                folder=r.get("folder"), analysis=r.get("analysis"), cost_record=r.get("cost_record")))
    return sorted(out, key=lambda x: x["at"] or "")


def criterion5(t5):
    rows, bad = [], []
    for it in starts(t5):
        appendix = it["kind"] == "estimate_start" and it["row"] == R5.ROW_APPENDIX
        target = dict(process_id=it["process_id"]) if it["kind"] == "estimate_start" else dict(folder=it["folder"])
        name = it["cost_record"]
        rec = None if not name else R5.read_json_or_none(R5.cost_root(t5) / name)
        row = dict(kind=it["kind"], start=target, session_id=it["session_id"], cost_record=name or NONE,
                   side="appendix" if appendix else "required")
        if rec is None:
            row.update(result=NOT_YET if not name else UNREADABLE, met=False)
        else:
            side = rec.get("appendix" if appendix else "required") or {}
            row.update(names_start=rec.get("starts") == target, check_passed=rec.get("passed") is True,
                       side_ok=side.get("ok") is True, drive_ok=rec.get("drive_ok") is True,
                       drive_read=bool((rec.get("drive") or {}).get("readable")))
            row["met"] = row["names_start"] and row["check_passed"] and row["side_ok"] and row["drive_ok"]
        rows.append(row)
        if not row["met"]:
            bad.append(f"{it['kind']} {target}")
    return dict(passed=bool(rows) and not bad, starts=rows, not_met=bad)


# ----------------------------------------------------------------------------- criteria 6 to 8

def tool_differences(man, rr, now):
    """The recorded versions and tool SHA-256 that are not this runtime's and today's files'."""
    out = []
    for k, v in sorted((man.get("tool") or {}).items()):
        if k.endswith("_sha256"):
            f = HERE / f"{k[:-len('_sha256')]}.py"
            cur = C.sha256_file(f) if f.is_file() else None
            if cur != v:
                out.append(dict(item=k, recorded=v, now=cur))
        elif k in ("numpy", "torch") and now.get(k) != v:
            out.append(dict(item=f"{k} (manifest)", recorded=v, now=now.get(k)))
    for k in ("matplotlib", "torch"):
        v = (rr.get("versions") or {}).get(k)
        if v != now.get(k):
            out.append(dict(item=f"{k} (run_record.json)", recorded=v, now=now.get(k)))
    return out


def run_again(folder, script, rr, man):
    """The recorded arguments with --out alone changed to a temporary folder; manifest.json and every output compared
    with the recorded SHA-256."""
    args = list(rr["args"])
    i = args.index("--out")
    tmp = R5.new_folder(C.tmp_dir(), prefix="todo5_check_rerun_")
    args[i + 1] = str(tmp / "out")
    try:
        child = R5.run_child([R1.torch_python(), "-u", str(script), *args], tmp, "rerun")
        out = tmp / "out"
        if child["exit_code"] != 0 or not (out / "manifest.json").is_file():
            return dict(ran=True, same=False, exit_code=child["exit_code"])
        differ = [n for n, sha in sorted((man.get("outputs") or {}).items())
                  if not (out / n).is_file() or C.sha256_file(out / n) != sha]
        same_man = C.sha256_file(out / "manifest.json") == rr.get("manifest_sha256")
        return dict(ran=True, same=same_man and not differ, manifest_same=same_man, differ=differ,
                    exit_code=0, seconds=child["seconds"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def analysis_read(folder, script, now, inputs_check=None):
    rr = C.read_json(folder / "run_record.json")
    man = C.read_json(folder / "out" / "manifest.json")
    out = dict(folder=folder.name, exit_code=rr.get("exit_code"),
               two_runs_same=(rr.get("comparison") or {}).get("same") is True)
    if inputs_check is not None:
        new = inputs_check(folder)
        out["estimates_not_in_inputs"] = new
        if new:
            out.update(rerun="入力が変わった（`figb --scope all`をもう一度）", rerun_same=False, inputs_changed=True)
            return out
    diffs = tool_differences(man, rr, now)
    out["differences"] = diffs
    if diffs:
        out.update(rerun="版か道具が違うので、もう一度は走らせない", rerun_same=None)
    else:
        again = run_again(folder, script, rr, man)
        out.update(rerun=again, rerun_same=again["same"])
    return out


def criterion6(t5, now):
    folder = R5.newest_analysis(t5, "figA")
    if folder is None:
        return dict(passed=False, figA=NOT_YET)
    out = analysis_read(folder, R5.FIGA_PY, now)
    copied = R5.read_json_or_none(folder / "out" / "figA_copied.json") or {}
    checks = copied.get("rule13_recheck")
    out["rule13_recheck_all_same"] = isinstance(checks, list) and bool(checks) and \
        all(c.get("same") is True for c in checks)
    out["passed"] = out["exit_code"] == 0 and out["two_runs_same"] and out["rule13_recheck_all_same"] and \
        out["rerun_same"] is not False
    return out


def criterion7(t5, now):
    folder = R5.newest_analysis(t5, "figB", "all")
    if folder is None:
        return dict(passed=False, figB_all=NOT_YET)
    out = analysis_read(folder, R5.FIGB_PY, now, inputs_check=lambda f: R5.figb_current(t5, f))
    line3 = R5.newest_analysis(t5, "figB", "line3")
    out["line3"] = NONE if line3 is None else line3.name
    if line3 is not None:
        c3 = R5.read_json_or_none(folder / "compare_line3.json")
        out["compare_line3"] = NOT_YET if c3 is None else ("passed" if c3.get("passed") is True else "not passed")
        line3_ok = c3 is not None and c3.get("passed") is True
    else:
        line3_ok = True
    out["passed"] = out["exit_code"] == 0 and out["two_runs_same"] and out["rerun_same"] is not False and \
        not out.get("inputs_changed") and line3_ok
    return out


def criterion8(t5):
    I5 = R5.items5()
    out, ok = {}, True
    for kind, mod, attr, scope in (("figA", ("todo5_figa", "exp07_todo5_figa"), "FOR_CD", None),
                                   ("figB_all", ("todo5_figb", "exp07_todo5_figb"), "FOR_CD_ALL", "all")):
        folder = R5.newest_analysis(t5, "figA" if scope is None else "figB", scope)
        if folder is None:
            out[kind] = NOT_YET
            ok = False
            continue
        n, err = safe(lambda: I5.check_for_cd(folder / "out", getattr(R5._load(*mod), attr)))
        out[kind] = dict(folder=folder.name, found=n is not None, error=err)
        ok = ok and n is not None
    return dict(passed=ok, **out)


# ----------------------------------------------------------------------------- criterion 9

def drivecheck_records(t5):
    return [r for r in R5.setup_records(t5) if r.get("role") == "drivecheck"]


def criterion9(t5):
    U = _load("todo5_upload_wandb", "exp07_todo5_upload_tool")
    recs = []
    for kind, name, path, _ in U.targets(t5):
        if kind == "check":
            continue
        rec = R5.read_json_or_none(path)
        recs.append((name, UNREADABLE if rec is None else rec.get("wandb_status")))
    missing = sorted(n for n, s in recs if s != "ok")
    dcs = sorted(drivecheck_records(t5), key=lambda r: r.get("record_id") or "")
    if not dcs:
        return dict(passed=False, wandb_records=len(recs), wandb_not_ok=missing, drivecheck=NOT_YET)
    last = dcs[-1]
    now_files = {f["file"] for f in R5.drivecheck_targets(t5)}
    seen = {f.get("file") for f in last.get("files") or []}
    new = sorted(now_files - seen)
    counts = last.get("counts") or {}
    dc_ok = last.get("checked_all_match") is True and counts.get("mismatch") == 0 and counts.get("missing") == 0 \
        and counts.get("not_checkable_here") == 0
    return dict(passed=bool(recs) and not missing and not new and dc_ok, wandb_records=len(recs),
                wandb_not_ok=missing, drivecheck=last.get("record_id"), drivecheck_counts=counts,
                drivecheck_not_checkable=last.get("not_checkable") or [], files_new_since=new)


# ----------------------------------------------------------------------------- the reports

def lost_outside(t5):
    """Copied from exp07_todo4_check.py (todo5's sessions): the units between one session's last reading and the next
    session's first."""
    ss = sorted(TC.sessions(t5), key=lambda s: s.get("opened_epoch") or 0)
    out, total = [], Decimal(0)
    for a, b in zip(ss, ss[1:]):
        ra = sorted(a.get("readings", []), key=lambda r: r["epoch"])
        rb = sorted(b.get("readings", []), key=lambda r: r["epoch"])
        if not ra or not rb:
            continue
        lost = TC.dec(ra[-1]["units"]) - TC.dec(rb[0]["units"])
        total += lost
        out.append(dict(after=a["session_id"], before=b["session_id"], units=str(lost)))
    return dict(rows=out, total=str(total))


def units_report(root, t5):
    prod = TC.used_so_far(TC.sessions(R5.todo4_of(root)))
    ss = TC.sessions(t5)
    used = TC.used_so_far([s for s in ss if not s.get("appendix")])
    app = TC.used_so_far([s for s in ss if s.get("appendix")])
    total = prod + used
    return dict(production_used=str(prod), todo5_used=str(used), combined=str(total), limit=str(R5.LIMIT_REQUIRED),
                left_to_limit=str(R5.LIMIT_REQUIRED - total), appendix_used=str(app),
                appendix_limit=str(R5.LIMIT_APPENDIX), appendix_left=str(R5.LIMIT_APPENDIX - app),
                open_sessions=[s["session_id"] for s in ss if not s.get("closed")])


def cost_report(st):
    """Each Figure B row's estimate and actual (JSON only)."""
    table, _, _ = R5.cost_table(st.root)
    req = R5.required_cost(st, table)
    return dict(rows=req["rows"], remaining=req["remaining"], intervals=req["intervals"])


def process_report(t5):
    out = []
    for d in R5.process_dirs(t5):
        sup = R5.read_json_or_none(d / "supervisor.json") or {}
        children = []
        for ch in sup.get("children") or []:
            rec = R5.read_json_or_none(d / ch["record"]) or {}
            rows = rec.get("rows") or []
            children.append(dict(index=ch.get("index"), retry=ch.get("retry"), outcome=ch.get("outcome"),
                                 exit_code=ch.get("exit_code"), signal=ch.get("signal"),
                                 record_status=rec.get("status"), points=len(rows), counts=rec.get("counts"),
                                 prep_seconds=rec.get("prep_seconds"),
                                 seconds=[r.get("seconds") for r in rows], exception_type=rec.get("exception_type")))
        out.append(dict(process_id=d.name, run_id=sup.get("run_id"), label=sup.get("label"), kind=sup.get("kind"),
                        status=sup.get("status") or UNREADABLE, closing=sup.get("closing"),
                        retries=sum(1 for c in children if c["retry"]), children=children,
                        flags=sup.get("flags") or []))
    return out


def appendix_report(st):
    app = st.appendix()
    rows = []
    for r in app["rows"]:
        ck = st.checkpoints(r["run_id"])
        rows.append(dict(label=R5.label(r), run_id=r["run_id"],
                         done=sum(1 for c in ck["included"] if point_kind(st.prefix(r["run_id"], c["step"]))),
                         checkpoints=len(ck["included"]),
                         excluded=[dict(step=x["step"], file=x["file"], reason=x["reason"]) for x in ck["excluded"]]))
    return dict(runs=rows, skipped=app["skipped"])


def first_check_report(t5):
    out = []
    for f, r in R5.first_checks(t5):
        if r is None:
            out.append(dict(folder=f.name, record=NOT_YET))
            continue
        out.append(dict(folder=f.name, passed=r.get("passed"), seconds=r.get("seconds"), failure=r.get("failure"),
                        gpu_name=r.get("gpu_name"), max_relative_difference=r.get("max_relative_difference")))
    return out


def versions_report(t5):
    out = []
    for r in R5.setup_records(t5):
        if r.get("role") in ("a100", "cpu"):
            v = r.get("versions") or {}
            out.append(dict(where=f"setup/{r.get('record_id')}", runtime_id=r.get("runtime_id"),
                            numpy=v.get("numpy"), matplotlib=v.get("matplotlib"), torch=v.get("torch")))
    for kind in ("figA", "figB"):
        for folder in R5.analysis_folders(t5, kind):
            rr = R5.read_json_or_none(folder / "run_record.json")
            if rr is not None:
                v = rr.get("versions") or {}
                out.append(dict(where=f"{kind}/{folder.name}", runtime_id=rr.get("runtime_id"), numpy=v.get("numpy"),
                                matplotlib=v.get("matplotlib"), torch=v.get("torch")))
    return out


def flag_report(t5):
    return [dict(file=p.name, kind=f.get("kind"), run_id=f.get("run_id"), process_id=f.get("process_id"),
                 reason=f.get("reason"), resolved_at=f.get("resolved_at"), note=f.get("note"))
            for p, f in R5.flags(t5)]


# ----------------------------------------------------------------------------- the summary

def summarize(root, t5):
    R5.SHA_CACHE_ON = False  # every file is read again
    res = dict(made_at=C.iso(), root=str(root), drive=str(t5), commit=safe(TC.commit)[0], test_mode=C.test_mode())
    st = R5.State(root, t5)
    now, nerr = safe(R5.versions_now)
    now = now or {}
    res["versions_now"] = dict(now, error=nerr)
    crit = {}
    for k, fn in (("1", lambda: criterion1(t5)), ("2", lambda: criterion2(t5)), ("3", lambda: criterion3(t5)),
                  ("4", lambda: criterion4(st, t5)), ("5", lambda: criterion5(t5)), ("6", lambda: criterion6(t5, now)),
                  ("7", lambda: criterion7(t5, now)), ("8", lambda: criterion8(t5)), ("9", lambda: criterion9(t5))):
        got, err = safe(fn)
        crit[k] = got if got is not None else dict(passed=False, error=err)
    res["criteria"] = crit
    res["all_passed"] = all(v["passed"] for v in crit.values())
    for key, fn in (("units", lambda: units_report(root, t5)), ("processes", lambda: process_report(t5)),
                    ("flags", lambda: flag_report(t5)), ("appendix", lambda: appendix_report(st)),
                    ("first_checks", lambda: first_check_report(t5)), ("lost_outside_sessions", lambda: lost_outside(t5)),
                    ("versions", lambda: versions_report(t5))):
        got, err = safe(fn)
        res[key] = got if got is not None else dict(error=err)
    got, err = safe(cost_report, st)
    res["cost_json_only"] = got if got is not None else dict(error=err)
    return res


# ----------------------------------------------------------------------------- output

def fmt(x):
    """Copied from exp07_todo4_check.py."""
    if x is None:
        return NOT_YET
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def js(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)


def secs(xs):
    return ", ".join("-" if not isinstance(x, (int, float)) else f"{x:.1f}" for x in xs) or "-"


def markdown(res):
    """The summary without a value: states, names, counts, seconds and units used; the cost numbers stay in the
    JSON."""
    L = [f"# exp07 TODO5 まとめ ({res['made_at']})", "", f"- Drive: `{res['drive']}`; commit `{res['commit']}`"
         + ("; test mode" if res["test_mode"] else ""), ""]
    L += ["## 合格基準", ""]
    for k, v in res["criteria"].items():
        extra = {kk: vv for kk, vv in v.items() if kk != "passed"}
        L.append(f"- {k}: {'満たす' if v['passed'] else '満たさない'} {js(extra)}")
    L.append(f"\n- すべて満たす: {res['all_passed']}")
    u = res["units"]
    L += ["", "## ユニット（基準ではない）", ""]
    if "error" in u:
        L.append(f"- {UNREADABLE}（{u['error'].split(':')[0]}）")
    else:
        L.append(f"- 本番 {u['production_used']} ＋ todo5（付録でないセッション） {u['todo5_used']} ＝ {u['combined']}；"
                 f"340までの差 {u['left_to_limit']}")
        L.append("- 付録の累計と50の差、行ごとの見込みと実績：JSONだけ")
        L.append(f"- 開いているセッション: {', '.join(u['open_sessions']) or NONE}")
    lo = res["lost_outside_sessions"]
    L.append(f"- セッションの外で減った分（数えない）: "
             + (UNREADABLE if "error" in lo else f"{lo['total']} {js(lo['rows'])}"))
    L += ["", "## 推定process", "", "| process | run | 種類 | 状態 | 子（結果、点、秒） | やり直し |", "|---|---|---|---|---|---|"]
    procs = res["processes"]
    for p in procs if isinstance(procs, list) else []:
        kids = "; ".join(f"a{c['index']} {fmt(c['outcome'])}, {c['points']}, {secs(c['seconds'])}"
                         for c in p["children"]) or "-"
        L.append(f"| {p['process_id']} | {fmt(p['label'])} | {fmt(p['kind'])} | {fmt(p['status'])} | {kids} | "
                 f"{p['retries']} |")
    if not isinstance(procs, list):
        L.append(f"| {UNREADABLE} | | | | | |")
    L += ["", "## 相談の印", ""]
    fl = res["flags"]
    L += [f"- {f['file']}: {f['kind']} {fmt(f['run_id'])}、解いた {fmt(f['resolved_at'])}、note {fmt(f['note'])}"
          for f in (fl if isinstance(fl, list) else [])] or [f"- {NONE}"]
    L += ["", "## 付録の組", ""]
    app = res["appendix"]
    if "error" in app:
        L.append(f"- {UNREADABLE}")
    else:
        L += [f"- {r['label']}: {r['done']}/{r['checkpoints']} 済んだ；除いた保存点 {js(r['excluded']) if r['excluded'] else NONE}"
              for r in app["runs"]] or [f"- {NONE}"]
        L.append(f"- 除いたrun: {js(app['skipped']) if app['skipped'] else NONE}")
    L += ["", "## 最初の確かめ", ""]
    fc = res["first_checks"]
    for r in fc if isinstance(fc, list) else []:
        if r.get("record") == NOT_YET:
            L.append(f"- {r['folder']}: record.json {NOT_YET}")
            continue
        s = r.get("seconds") or {}
        L.append(f"- {r['folder']}: 合格 {r['passed']}；秒 F16 {secs(s.get('f16_rows') or [])}（準備 "
                 f"{secs([s.get('f16_prep')])}）、figb_estimate {secs([s.get('figb_estimate')])}")
    if not fc:
        L.append(f"- {NOT_YET}")
    L += ["", "## 版", ""]
    vs = res["versions"]
    L += [f"- {v['where']}（{fmt(v['runtime_id'])}）: numpy {fmt(v['numpy'])}, matplotlib {fmt(v['matplotlib'])}, torch "
          f"{fmt(v['torch'])}" for v in (vs if isinstance(vs, list) else [])] or [f"- {NOT_YET}"]
    if not res["all_passed"]:
        L += ["", CONSULT_LINE]
    return "\n".join(L) + "\n"


def write_outputs(t5, res):
    """Copied from exp07_todo4_check.py (todo5's name)."""
    folder = R5.check_root(t5)
    stamp = C.compact()
    base = folder / f"todo5_{stamp}"
    k = 1
    while base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        k += 1
        base = folder / f"todo5_{stamp}_{k}"
    TC.drive_write(base.with_suffix(".json"), C.json_text(res), create=True)
    TC.drive_write(base.with_suffix(".md"), markdown(res), create=True)
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root")
    ap.add_argument("--drive")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else R5.default_root()
    t5 = Path(args.drive) if args.drive else root / "todo5"
    try:
        TC.require_drive()
        res = summarize(root, t5)
        base = write_outputs(t5, res)
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {type(e).__name__}（{e if isinstance(e, C.ToolError) else 'the text is not shown'}）",
              file=sys.stderr)
        return 1
    print(markdown(res))
    print(f"written: {base.name}.json and {base.name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
