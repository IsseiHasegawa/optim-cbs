"""exp07 TODO4's summary (todo/todo4.md, v4, approved 2026-12-25 12:03 EST: "合格基準", "止める条件と相談", "費用の規則",
"記録" and the first check's reference; the part 14b request of 2026-12-25, sec. 5), from the records on Drive.
Standard library only; reads, never changes a record or a decision, and never calls the Drive API (it also runs on the
CPU runtime).

    python -u exp07_todo4_check.py [--drive <dir>]

Writes MyDrive/optim-cbs/exp07/todo4/check/todo4_<UTC>.json and .md (a name already there is never written over) and
prints the .md. What is not there yet is shown as "まだない"; what cannot be read as "読めない".

合格基準 (todo4.md 1 to 5, as the request's sec. 5 reads them): 1 every planned group (line 3, 2 and 1's base groups and
the ones rule 13 added) done, an unreached one recorded as unreached (a line whose rule 13 is not written yet leaves
the planned groups unknown, so it does not pass); 2 every decision whose "when" holds is written and equals its value
computed again from the groups' state.json results; 3 every training run's config.json (and config.resume<n>.json)
on Drive has deterministic.enabled false, any other marked; 4 production's units at most 340, or the excess no more
than the units after the last start (in time) over that start's counted estimate (commit 32: the intervals of that
start's process only; each group's estimate at its first start and its actual over all its intervals listed), every
storageQuota reading (setup and each start) below 350 x 10^9 bytes, every Drive estimate in the groups' plan.jsonl
(the run and resume rows' drive_estimate and the drive_stop rows, commit 32) below 350 x 10^9 bytes, and every trash
reading 0 files; 5 every production run's ledger and every setup and drivecheck record on W&B, and the last drivecheck
checked every run with every file matching. Reported as well: each run's state, copies, resumes, resume states written
by time (the rows with a slot in Drive's state_index.jsonl, commit 32), blank failures, the Drive estimates, the first
check's ratio, the acks, the local deletions, the units lost outside sessions and each group process's ended_by (or
"ない"); for reference only, line 3/65,536's points 4 and 5 beside the crossing of L* by stage 2's 65,536 run.

Copied from exp07_todo3_check.py: safe, norm (the same), fmt, write_outputs (todo4's name), blank_failures,
session_rows, wandb_rows and drive_rows (todo4's runs and records). Copied from train_exp07.py, unchanged:
crossing_step (this tool imports no torch).
"""
import argparse
import importlib.util
import json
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


M = _load("todo4_run", "exp07_todo4_run_tool")
TC, C, I4, R4 = M.TC, M.C, M.I4, M.R4

NOT_YET = "まだない"
UNREADABLE = "読めない"
NONE = "ない"


def safe(fn, *args, **kw):
    """(value, None) or (None, the error's text): a summary shows what it cannot compute instead of stopping."""
    try:
        return fn(*args, **kw), None
    except Exception as e:  # noqa: BLE001 - shown in the summary
        return None, f"{type(e).__name__}: {e}"


def norm(x):
    return json.loads(C.json_text(x))


def crossing_step(points, target):
    """Part 2b (f): points are (step, loss) in step order. The first point (s2, L2) with L2 < target and the point
    (s1, L1) before it give S = s1 + (s2 - s1)(L1 - target)/(L1 - L2). S is s2 when no point comes before it, and None
    when no point is below the target."""
    prev = None
    for s2, L2 in points:
        if L2 < target:
            if prev is None:
                return float(s2)
            s1, L1 = prev
            return s1 + (s2 - s1) * (L1 - target) / (L1 - L2)
        prev = (s2, L2)
    return None


# ----------------------------------------------------------------------------- the groups

def planned_groups(decisions):
    """[(line, batch)] of every group production runs, and the lines whose rule 13 is not written (their added
    groups are unknown)."""
    keys, unknown = [], []
    for line in I4.LINE_ORDER:
        r13 = decisions.get(f"rule13_l{line}")
        if r13 is None:
            unknown.append(line)
        keys += [(line, b) for b in I4.line_batches(line, [] if r13 is None else r13["added"])]
    return keys, unknown


def process_rows(drive, gid):
    """Each group process (its process_start row) with its process_end row's ended_by, or "ない"."""
    plan = C.read_jsonl(M.group_dir(drive, gid) / "plan.jsonl")
    out, ends = [], {r.get("process"): r for r in plan if r.get("kind") == "process_end"}
    for r in plan:
        if r.get("kind") == "process_start":
            end = ends.get(r.get("process"))
            out.append(dict(process=r.get("process"), at=r.get("at"), runtime_id=r.get("runtime_id"),
                            ended_by=NONE if end is None else end.get("ended_by"),
                            exit_code=None if end is None else end.get("exit_code")))
    return out


def group_rows(drive, groups, decisions):
    keys, unknown = planned_groups(decisions)
    rows = {}
    for key in keys + [k for k in groups if k not in keys]:
        g = groups.get(key)
        gid = I4.group_id(*key)
        res = (g or {}).get("result") or {}
        rows[M.gname(key)] = dict(
            group_id=gid, planned=key in keys, state=None if g is None else g["state"],
            reason=None if g is None else g["reason"], marks=[] if g is None else g["marks"],
            selected=res.get("selected"), S2=(res.get("seed2") or {}).get("S"),
            seed2_common=(res.get("seed2") or {}).get("common"),
            aux=[dict(mult=a.get("mult"), status=a.get("status"), S=a.get("S")) for a in res.get("aux") or []],
            processes=process_rows(drive, gid) if g is not None else [])
    return rows, unknown


def criterion1(rows, unknown):
    planned = {n: r for n, r in rows.items() if r["planned"]}
    bad = [f"{n}: {r['state'] or 'not started'}" for n, r in planned.items() if r["state"] not in ("done", "unreached")]
    unreached = sorted(n for n, r in planned.items() if r["state"] == "unreached")
    if unknown:
        bad.append(f"rule 13 is not written for lines {unknown}: the added groups are not known yet")
    return dict(passed=not bad, not_done=bad, unreached=unreached)


def decisions_rows(drive, groups, decisions):
    out = {}
    for name in R4.DECISIONS:
        due = R4.decision_due(name, groups)
        value, err = safe(R4.compute_decision, name, groups) if due else (None, None)
        written = name in decisions
        out[name] = dict(due=due, written=written, same=None if not (due and written) or err else
                         norm(value) == decisions[name], error=err, value=decisions.get(name))
    return out


def criterion2(dec_rows):
    bad = []
    for name, d in dec_rows.items():
        if d["due"] and not d["written"]:
            bad.append(f"{name}: due and not written")
        elif d["written"] and not d["due"]:
            bad.append(f"{name}: written, but its groups are not done now")
        elif d["due"] and d["same"] is not True:
            bad.append(f"{name}: not the value computed again" + (f" ({d['error']})" if d["error"] else ""))
    return dict(passed=not bad, bad=bad)


# ----------------------------------------------------------------------------- the runs

def run_rows(drive):
    """Every production run on Drive (with a ledger): its status, resumes, copies, mode and Drive estimate."""
    estimates = {}
    for gdir in sorted(M.groups_root(drive).glob(f"{I4.PREFIX}*")) if M.groups_root(drive).is_dir() else []:
        for r in C.read_jsonl(gdir / "plan.jsonl"):
            if r.get("kind") in ("run", "resume") and r.get("drive_estimate") is not None:
                estimates.setdefault(r["run_id"], []).append(dict(kind=r["kind"], **r["drive_estimate"]))
    out = {}
    for rid in M.production_runs(drive):
        led = TC.read_ledger(drive, rid) or {}
        folder = Path(drive) / rid
        end = C.read_json(folder / "end.json") if (folder / "end.json").is_file() else None
        modes = {}
        for p in [folder / "config.json"] + sorted(folder.glob("config.resume*.json")):
            if p.is_file():
                cfg, err = safe(C.read_json, p)
                modes[p.name] = UNREADABLE if cfg is None else (cfg.get("deterministic") or {}).get("enabled")
        copies = dict(ok=0, not_ok=[])
        last = {}
        for p in sorted((folder / "supervisor").glob("mirror_log_*.jsonl")):
            for row in C.read_jsonl(p):
                last[row.get("file")] = row
        for f, row in sorted(last.items()):
            if row.get("result") == "ok":
                copies["ok"] += 1
            else:
                copies["not_ok"].append(f"{f}: {row.get('result')}")
        # commit 32: the resume states written by time, the rows with a slot in Drive's state_index.jsonl
        idx, err = safe(C.read_jsonl, folder / "state_index.jsonl")
        states = UNREADABLE if err else sum(1 for row in idx if isinstance(row, dict) and row.get("slot"))
        out[rid] = dict(status=led.get("status"), group_id=led.get("group_id"), role=led.get("role"),
                        point=led.get("point"), end=None if end is None else end.get("status"),
                        resumes=[(r.get("select") or {}).get("chosen") for r in led.get("resumes", [])],
                        resume_refused=len(led.get("resume_refused", [])), deterministic=modes, copies=copies,
                        drive_estimates=estimates.get(rid, []), time_states=states,
                        wandb_status=led.get("wandb_status"))
    return out


def criterion3(runs):
    marked = [f"{rid}: {name} deterministic.enabled {v}" for rid, r in runs.items()
              for name, v in r["deterministic"].items() if v is not False]
    missing = [rid for rid, r in runs.items() if "config.json" not in r["deterministic"]]
    return dict(passed=bool(runs) and not marked and not missing, marked=marked, without_config=missing)


def blank_failures(drive):
    """Copied from exp07_todo3_check.py (todo4's runs): blank rows with a file that is not ok."""
    out = []
    for p in sorted(Path(drive).glob(f"{I4.PREFIX}*/state_index.jsonl")):
        for row in C.read_jsonl(p):
            if row.get("kind") != "blank":
                continue
            bad = [f for f in row.get("files", []) if f.get("result") != "ok"]
            if bad:
                out.append(dict(run_id=p.parent.name, step=row.get("step"), files=bad))
    return out


# ----------------------------------------------------------------------------- units, Drive and the trash

def session_rows(drive):
    """Copied from exp07_todo3_check.py (each start's group and refusal)."""
    out = []
    for s in TC.sessions(drive):
        out.append(dict(session_id=s["session_id"], closed=s.get("closed"), gpu_kind=s.get("gpu_kind"),
                        units=str(M.session_units(s)), per_hour=s.get("per_hour"), purchases=s.get("purchases"),
                        from_other_runtime=bool(s.get("closed_from_other_runtime")),
                        items=[(i.get("item"), i.get("process_id"), i.get("refused")) for i in s.get("items", [])]))
    return out


def lost_outside(drive):
    """The units between one session's last reading and the next session's first (todo4.md "費用の規則": reported,
    not counted), with the purchases of neither."""
    ss = sorted(TC.sessions(drive), key=lambda s: s.get("opened_epoch") or 0)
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


def start_items(drive):
    """Every start that launched a group process, in time order, from the sessions' items."""
    out = []
    for s in TC.sessions(drive):
        for it in s.get("items", []):
            if it.get("process_id") and it.get("group_id"):
                out.append(dict(it, session_id=s["session_id"]))
    return sorted(out, key=lambda it: it.get("at") or "")


def counted_at(it):
    """The counted units of a start's own group in its cost check (None when it has no such row)."""
    row = next((r for r in (it.get("cost_check") or {}).get("rows", [])
                if r.get("kind") == "group" and I4.group_id(r["line"], r["batch"]) == it["group_id"]), None)
    return None if row is None else row["counted"]


def units_rows(drive):
    """Each group's estimate at its first start and its actual over all its intervals; commit 32: criterion 4 compares
    the last start (in time) with the units after it, the intervals of that start's process only."""
    used = M.production_used(drive)
    units = R4.group_units(TC.sessions(drive))
    starts = start_items(drive)
    per = {}
    for it in starts:
        e = per.setdefault(it["group_id"], dict(estimate_at_first_start=counted_at(it), first_start_at=it.get("at"),
                                                starts=0, actual=units["groups"].get(it["group_id"], "0")))
        e["starts"] += 1
    limit = I4.UNITS_LIMIT
    over = used - limit
    last_start, over_by_last = None, None
    if starts:
        it = starts[-1]
        after = sum((Decimal(iv["units"]) for iv in units["intervals"] if iv.get("process_id") == it["process_id"]),
                    Decimal(0))
        counted = counted_at(it)
        if counted is not None:
            over_by_last = after - Decimal(counted)
        last_start = dict(group_id=it["group_id"], process_id=it["process_id"], at=it.get("at"),
                          estimate_at_start=counted, actual_after_start=str(after))
    passed = used <= limit or (over_by_last is not None and over <= over_by_last)
    return dict(used=str(used), limit=str(limit), passed=passed,
                last_group=None if last_start is None else last_start["group_id"], last_start=last_start,
                last_actual_over_estimate=None if over_by_last is None else str(over_by_last), groups=per,
                intervals=units["intervals"])


def drive_readings(drive):
    out = []
    for _, r in M.records(drive, "setup"):
        if r.get("drive_usage_bytes") is not None:
            out.append(dict(where=r["record_id"], usage=r["drive_usage_bytes"], at=r.get("drive_read_at")))
    for it in start_items(drive):
        q = it.get("drive") or {}
        if q.get("usage") is not None:
            out.append(dict(where=f"start {it['group_id']} ({it['process_id']})", usage=q["usage"],
                            at=q.get("read_at")))
    return out


def trash_rows(drive):
    out = []
    for p in M.trash_readings(drive):
        r, err = safe(C.read_json, p)
        out.append(dict(file=p.name, error=err) if r is None else
                   dict(file=p.name, run_id=r.get("run_id"), found=r.get("found"),
                        usage_in_drive_trash=r.get("usage_in_drive_trash")))
    return out


def in_group_estimates(drive):
    """Commit 32 (todo4.md 止める条件 5): every Drive estimate a group process made, from each group's plan.jsonl: the
    run and resume rows' drive_estimate.estimate (a row without one is skipped) and the drive_stop rows' estimate."""
    out = []
    for gdir in sorted(M.groups_root(drive).glob(f"{I4.PREFIX}*")) if M.groups_root(drive).is_dir() else []:
        for r in C.read_jsonl(gdir / "plan.jsonl"):
            kind = r.get("kind")
            if kind in ("run", "resume") and r.get("drive_estimate") is not None:
                est = r["drive_estimate"].get("estimate")
            elif kind == "drive_stop":
                est = r.get("estimate")
            else:
                continue
            out.append(dict(group_id=gdir.name, kind=kind, run_id=r.get("run_id"), run_ids=r.get("run_ids"),
                            process=r.get("process"), estimate=est))
    return out


def criterion4(units, readings, trash, estimates):
    over = [f"{x['where']}: {x['usage']}" for x in readings if not R4.drive_ok(int(x["usage"]))]
    found = [f"{t['file']}: {t.get('found', UNREADABLE)}" for t in trash if t.get("found") != 0]
    # commit 32: an estimate that is not an integer below the limit (or not an integer at all) does not pass
    est_over = [dict(group_id=e["group_id"], kind=e["kind"], run_id=e["run_id"], run_ids=e["run_ids"],
                     estimate=e["estimate"]) for e in estimates
                if not (isinstance(e["estimate"], int) and not isinstance(e["estimate"], bool)
                        and R4.drive_ok(e["estimate"]))]
    return dict(passed=units["passed"] and bool(readings) and not over and not found and not est_over,
                units_used=units["used"], limit=units["limit"], drive_over=over, in_group_estimates=len(estimates),
                in_group_estimates_over=est_over, trash_found=found,
                trash_note=None if trash else "no trash reading (no complete run had its slots blanked)")


def deletion_rows(drive):
    folder = M.deletions_dir(drive)
    out = []
    for p in sorted(folder.glob("deleted_*.json")) if folder.is_dir() else []:
        r, err = safe(C.read_json, p)
        out.append(dict(file=p.name, error=err) if r is None else
                   dict(file=p.name, deleted=len(r.get("deleted", [])), bytes=r.get("bytes_deleted"),
                        kept=len(r.get("kept", []))))
    return out


def ack_rows(drive):
    out = {}
    for name in M.ACK_NAMES:
        p = M.decisions_dir(drive) / f"ack_{name}.json"
        if p.is_file():
            r = C.read_json(p)
            out[name] = dict(note=r.get("note"), at=r.get("at"))
    return out


# ----------------------------------------------------------------------------- W&B and drivecheck

def wandb_rows(drive, runs):
    """Copied from exp07_todo3_check.py (todo4's runs and records)."""
    out = {rid: r["wandb_status"] for rid, r in runs.items()}
    for role in ("setup", "drivecheck"):
        for folder, rec in M.records(drive, role):
            out[folder.name] = rec.get("wandb_status")
    return out


def drive_rows(drive):
    """Copied from exp07_todo3_check.py: the last drivecheck record, every run checked and every file matching."""
    recs = sorted((r for _, r in M.records(drive, "drivecheck")), key=lambda r: (r.get("at") or "", r["record_id"]))
    runs = M.production_runs(drive)
    if not recs:
        return dict(record=None, runs=len(runs), not_checked=runs, bad=[], passed=False)
    last = recs[-1]
    checked = set(last.get("runs_checked") or [])
    bad = [f"{f['run_id']}/{f['file']}: {f['result']}" for f in last.get("files", []) if f["result"] != "match"]
    not_checked = [rid for rid in runs if rid not in checked]
    per_run_ok = all((last.get("per_run") or {}).get(rid, {}).get("match") is True for rid in runs)
    return dict(record=last["record_id"], records=[r["record_id"] for r in recs], runs=len(runs),
                not_checked=not_checked, not_checkable=last.get("runs_not_checkable"), bad=bad,
                passed=bool(runs) and not not_checked and not bad and per_run_ok
                and last.get("checked_all_match") is True)


# ----------------------------------------------------------------------------- the first check's reference

def reference_65536(drive, groups):
    """For reference only (todo4.md 順番 1): line 3/65,536's points 4 and 5 (S and version) beside the crossing of L*
    by stage 2's 65,536 run (the ewa65k unit of stage 2's summary), per version of its val.jsonl."""
    out = dict(points=UNREADABLE, stage2=UNREADABLE)
    res = (groups.get((3, 65536)) or {}).get("result") or {}
    if res.get("points") is not None:
        out["points"] = [dict(point=p["point"], S=p["S"], version=p["version"], run_id=p["run_id"])
                         for p in res["points"] if p["point"] in (4, 5)]
    elif (3, 65536) not in groups:
        out["points"] = NOT_YET

    def stage2():
        inp = M.input_files()
        root = Path(drive).parent
        summ = json.loads((root / inp["stage2_summary"]["path"]).read_text())
        target = json.loads((root / inp["target"]["path"]).read_text())["value"]["L_star_float"]
        units = [u for u in summ["units"].values() if u.get("item") == "ewa65k" and u.get("status") == "complete"]
        if len(units) != 1:
            raise ValueError(f"stage 2's summary has {len(units)} complete ewa65k units, not 1")
        rid = units[0]["run_id"]
        path = root / "todo2" / rid / "val.jsonl"
        if not path.is_file():  # read_jsonl gives [] for a missing file: that is not a reading
            raise FileNotFoundError(f"{path} does not exist")
        rows = C.read_jsonl(path)
        if not rows:
            raise ValueError(f"{path} has no rows")
        versions = sorted({v for r in rows for v in r["versions"]})
        cross = {}
        for v in versions:
            pts = sorted((r["step"], r["versions"][v]["loss"]) for r in rows
                         if "extra" not in r["kinds"] and r["versions"].get(v) is not None)
            cross[v] = crossing_step(pts, target)
        return dict(run_id=rid, L_star=target, crossing=cross)
    got, err = safe(stage2)
    out["stage2"] = got if got is not None else UNREADABLE
    out["stage2_error"] = err
    return out


# ----------------------------------------------------------------------------- the summary

def summarize(drive):
    res = dict(made_at=C.iso(), drive=str(drive), commit=safe(TC.commit)[0], test_mode=C.test_mode())
    groups, decisions, acks = M.production_state(drive)
    res["groups"], unknown = group_rows(drive, groups, decisions)
    res["decisions"] = decisions_rows(drive, groups, decisions)
    fc = decisions.get("first_check") or ((groups.get(I4.FIRST_CHECK_GROUP) or {}).get("result") or {}).get(
        "first_check")
    res["first_check"] = None if fc is None else dict(ratio=fc.get("ratio"), lo=fc.get("lo"), hi=fc.get("hi"),
                                                     passed=fc.get("passed"), S_min=fc.get("S_min"),
                                                     S_ref=fc.get("S_ref"))
    res["acks"] = ack_rows(drive)
    res["runs"] = run_rows(drive)
    res["blank_failures"] = blank_failures(drive)
    res["sessions"] = session_rows(drive)
    res["units"] = units_rows(drive)
    res["lost_outside_sessions"] = lost_outside(drive)
    res["drive_readings"] = drive_readings(drive)
    res["in_group_estimates"] = in_group_estimates(drive)
    res["trash"] = trash_rows(drive)
    res["local_deletions"] = deletion_rows(drive)
    res["wandb"] = wandb_rows(drive, res["runs"])
    res["drivecheck"] = drive_rows(drive)
    res["reference_65536"] = reference_65536(drive, groups)
    res["criteria"] = {
        "1": criterion1(res["groups"], unknown),
        "2": criterion2(res["decisions"]),
        "3": criterion3(res["runs"]),
        "4": criterion4(res["units"], res["drive_readings"], res["trash"], res["in_group_estimates"]),
        "5": dict(passed=bool(res["wandb"]) and all(v == "ok" for v in res["wandb"].values())
                  and res["drivecheck"]["passed"],
                  wandb_missing=sorted(k for k, v in res["wandb"].items() if v != "ok"), drive=res["drivecheck"]),
    }
    res["all_passed"] = all(v["passed"] for v in res["criteria"].values())
    return res


# ----------------------------------------------------------------------------- output

def fmt(x):
    """Copied from exp07_todo3_check.py."""
    if x is None:
        return NOT_YET
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def js(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)


def markdown(res):
    L = [f"# exp07 TODO4 まとめ ({res['made_at']})", "", f"- Drive: `{res['drive']}`; commit `{res['commit']}`"
         + ("; test mode" if res["test_mode"] else ""), ""]
    L += ["## 組", "", "| 組 | 予定 | 状態 | 印 | 選んだ点 | $S_2$ | 補助 | processの終わり方 |",
          "|---|---|---|---|---|---|---|---|"]
    for name, g in res["groups"].items():
        sel = g["selected"]
        marks = js(g["marks"]) if g["marks"] else "-"
        L.append(f"| {name} | {'yes' if g['planned'] else 'no'} | {fmt(g['state'])} | {marks}"
                 f" | {'-' if sel is None else str(sel.get('point')) + ' (' + fmt(sel.get('S')) + ')'} | {fmt(g['S2'])}"
                 f" | {js(g['aux']) if g['aux'] else '-'} | "
                 f"{', '.join(str(p['ended_by']) for p in g['processes']) or '-'} |")
    L += ["", "## 判定", ""]
    for name, d in res["decisions"].items():
        L.append(f"- {name}: due {d['due']}, written {d['written']}, 計算し直しと同じ {fmt(d['same'])}"
                 + (f" ({d['error']})" if d["error"] else ""))
    fc = res["first_check"]
    L.append(f"- 最初の確かめの比: {NOT_YET if fc is None else fc['ratio']}"
             + ("" if fc is None else f"（幅 {fc['lo']} 〜 {fc['hi']}, 通った {fc['passed']}）"))
    L.append(f"- 確認（ack）: {js(res['acks']) if res['acks'] else NONE}")
    L += ["", "## run", "", "| run | 終わり方 | 組 | 役 | 再開 | 再開を拒まれた | 時間で書いた状態 | 写し（okでない） | 決定的モード "
          "| Driveの見積もり |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in res["runs"].items():
        est = ", ".join(str(e.get("estimate")) for e in r["drive_estimates"]) or "-"
        L.append(f"| `{rid}` | {fmt(r['status'])} | {fmt(r['group_id'])} | {fmt(r['role'])} | "
                 f"{', '.join(str(x) for x in r['resumes']) or '-'} | {r['resume_refused'] or '-'} | "
                 f"{r['time_states']} | {r['copies']['ok']} ({len(r['copies']['not_ok'])}) | "
                 f"{js(r['deterministic'])} | {est} |")
    L += ["", "## 置き場を短い中身にする処理の失敗", ""]
    L += [f"- `{b['run_id']}` step {b['step']}: {js(b['files'])}" for b in res["blank_failures"]] or [f"- {NONE}"]
    u = res["units"]
    L += ["", "## ユニット", "", "| 組 | 最初のstartでの見込み | startの数 | 実績（全部の区間） |", "|---|---|---|---|"]
    for gid, x in u["groups"].items():
        L.append(f"| {gid} | {fmt(x['estimate_at_first_start'])} | {x['starts']} | {x['actual']} |")
    ls = u["last_start"]
    L.append(f"\n- 本番の累計 {u['used']}（上限 {u['limit']}）; 最後のstart: "
             + (NOT_YET if ls is None else f"{ls['group_id']}（process {ls['process_id']}, {fmt(ls['at'])}）、"
                f"見込み {fmt(ls['estimate_at_start'])}、そのstartの後の実績 {ls['actual_after_start']}、"
                f"差 {fmt(u['last_actual_over_estimate'])}"))
    lo = res["lost_outside_sessions"]
    L.append(f"- セッションの外で減った分（数えない）: {lo['total']} {js(lo['rows'])}")
    L += ["", "## Drive・ゴミ箱・手元の保存点", ""]
    for x in res["drive_readings"]:
        L.append(f"- storageQuota usage {x['usage']} bytes: {x['where']} ({fmt(x['at'])})")
    over = res["criteria"]["4"]["in_group_estimates_over"]
    L.append(f"- 組の中のDriveの見積もり: {len(res['in_group_estimates'])} 件、上限以上 "
             + (js(over) if over else NONE))
    L += [f"- ゴミ箱の読み {t['file']}: {t.get('found', UNREADABLE)} 件 ({fmt(t.get('run_id'))})" for t in res["trash"]] \
        or [f"- ゴミ箱の読み: {NONE}"]
    L += [f"- 手元の保存点を消した記録 {d['file']}: {d.get('deleted')} 件, {d.get('bytes')} bytes" for d in
          res["local_deletions"]] or [f"- 手元の保存点を消した記録: {NONE}"]
    L += ["", "## W&B と drivecheck", ""]
    missing = sorted(k for k, v in res["wandb"].items() if v != "ok")
    L.append(f"- W&B: {len(res['wandb']) - len(missing)} / {len(res['wandb'])} が ok"
             + (f"; ok でない: {', '.join(missing)}" if missing else ""))
    d = res["drivecheck"]
    L.append(f"- 最後の drivecheck: {fmt(d['record'])}; 確かめていないrun {d['not_checked']}; 一致しないファイル {d['bad']}")
    ref = res["reference_65536"]
    L += ["", "## 参考（判定には使わない）", ""]
    L.append(f"- 線3・65,536の点4・5: {js(ref['points']) if isinstance(ref['points'], list) else ref['points']}")
    L.append(f"- 段2の65,536のrunが$L^*$を横切った位置: "
             f"{js(ref['stage2']) if isinstance(ref['stage2'], dict) else ref['stage2']}"
             + (f" ({ref['stage2_error']})" if ref.get("stage2_error") else ""))
    L += ["", "## 合格基準", ""]
    for k, v in res["criteria"].items():
        extra = {kk: vv for kk, vv in v.items() if kk != "passed"}
        L.append(f"- {k}: {'満たす' if v['passed'] else '満たさない'} {js(extra)}")
    L.append(f"\n- すべて満たす: {res['all_passed']}")
    return "\n".join(L) + "\n"


def write_outputs(drive, res):
    """Copied from exp07_todo3_check.py (todo4's name)."""
    folder = Path(drive) / "check"
    stamp = C.compact()
    base = folder / f"todo4_{stamp}"
    k = 1
    while base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        k += 1
        base = folder / f"todo4_{stamp}_{k}"
    TC.drive_write(base.with_suffix(".json"), C.json_text(res), create=True)
    TC.drive_write(base.with_suffix(".md"), markdown(res), create=True)
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else M.default_drive()
    try:
        TC.require_drive()
        res = summarize(drive)
        base = write_outputs(drive, res)
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(markdown(res))
    print(f"written: {base}.json and {base}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
