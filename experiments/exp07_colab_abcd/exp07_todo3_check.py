"""exp07 TODO3's summary (todo/todo3.md, approved 2026-12-24: "決め方" T, E, C, F and the reported values, "再開用の状態"
(statecheck), "費用と上限", "合格基準"; the part 13 request of 2026-12-24, sec. 3.1), from the records on Drive. Standard
library only; reads, never changes a record or a decision, and never calls the Drive API (it also runs on the CPU
runtime).

    python -u exp07_todo3_check.py [--drive <dir>]

Writes MyDrive/optim-cbs/exp07/todo3/check/todo3_<UTC>.json and .md (a name already there is never written over) and
prints the .md. For each unit it uses the last attempt; every attempt is listed with its resumes and resume_refused.
What is not there yet is shown as "まだない".

Rules T, E and C are computed again from Drive's val.jsonl and end.json of the three target runs (todo3_run's
compute_decisions, with V the versions of stage 2's summary chosen now) and compared with decisions/target.json and
decisions/common_tokens.json; rule F, the reported values and the notices come from the same computation.
合格基準 (todo3.md 1 to 6, as the request's sec. 3.1 reads them): 1 the three target runs' and the two statecheck runs'
last attempts complete; 2 L*, every E_l (none None) and T_c computed, and both decisions files there and the same as
computed again; 3 rule F's 1 and 2 recorded (computed for every line); 4 the last statecheck record has criteria 1 to 5
true; 5 stage 2's and stage 3's units used together at most 70 (decimals); 6 every stage-3 training run (interrupted
included) and every record on W&B, and the last drivecheck checked every run with every file matching.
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


M = _load("todo3_run", "exp07_todo3_run_tool")
TC, C, I, RU = M.TC, M.C, M.I, M.RU

NOT_YET = "まだない"


def safe(fn, *args, **kw):
    """(value, None) or (None, the error's text): a summary shows what it cannot compute instead of stopping."""
    try:
        return fn(*args, **kw), None
    except Exception as e:  # noqa: BLE001 - shown in the summary
        return None, f"{type(e).__name__}: {e}"


def norm(x):
    """A value as its JSON file holds it (int keys as strings)."""
    return json.loads(C.json_text(x))


# ----------------------------------------------------------------------------- runs

def attempt_rows(drive, unit):
    out = []
    for att, rid in M.attempts(drive, unit):
        led = TC.read_ledger(drive, rid) or {}
        out.append(dict(attempt=att, run_id=rid, status=M.run_status(drive, rid), segments=len(led.get("segments", [])),
                        resumes=[dict(reopened_from=r.get("reopened_from"),
                                      chosen=(r.get("select") or {}).get("chosen"), process_id=r.get("process_id"))
                                 for r in led.get("resumes", [])],
                        resume_refused=[dict(chosen=(r.get("select") or {}).get("chosen"),
                                             slots=(r.get("select") or {}).get("slots"), exit_code=r.get("exit_code"),
                                             process_id=r.get("process_id")) for r in led.get("resume_refused", [])],
                        kill=led.get("kill"), retry_of=led.get("retry_of"),
                        stage2_summary=led.get("stage2_summary")))
    return out


def units_of(drive):
    out = {}
    for unit in M.all_units(drive):
        status, att, rid, _ = M.unit_state(drive, unit)
        out[unit] = dict(role=I.role_of(unit), status=status, attempt=att, run_id=rid,
                         attempts=attempt_rows(drive, unit))
    return out


def criterion1(drive):
    """The three target runs' and the two statecheck runs' last attempts complete."""
    found, bad = {}, []
    for item in I.TARGET_ITEMS:
        st, err = safe(M.target_state, drive, item)
        if st is None:
            found[item] = dict(error=err)
            bad.append(f"{item}: {err}")
            continue
        unit, status, att, rid, _ = st
        found[item] = dict(run_id=rid, status=status)
        if status != "complete":
            bad.append(f"{item}: {rid or 'not started'} {status or ''}".rstrip())
    for tag in I.STATECHECK_TAGS:
        status, att, rid, _ = M.unit_state(drive, M.sc_unit(tag))
        found[f"statecheck_{tag}"] = dict(run_id=rid, status=status)
        if status != "complete":
            bad.append(f"statecheck ({tag}): {rid or 'not started'} {status or ''}".rstrip())
    return dict(passed=not bad, runs=found, not_complete=bad)


# ----------------------------------------------------------------------------- stage 2's values and the decisions

def stage2_used(drive, units):
    """The summary of stage 2 that this runtime's tool would choose now, the setup records' and the target runs'."""
    summ, err = safe(M.choose_summary)
    setups = [dict(record=r["record_id"], status=r.get("status"), file=(r.get("stage2") or {}).get("file"),
                   sha256=(r.get("stage2") or {}).get("sha256")) for _, r in M.records(drive, "setup")]
    runs = {}
    for unit, u in units.items():
        if u["role"] != "target" or u["run_id"] is None:
            continue
        led = TC.read_ledger(drive, u["run_id"]) or {}
        runs[u["run_id"]] = dict(summary=led.get("stage2_summary"), values=led.get("stage2_values_used"),
                                 sources=led.get("stage2_sources"), marked=led.get("stage2_marked"))
    used = {json.dumps(r["summary"], sort_keys=True) for r in runs.values()}
    return dict(chosen_now=None if summ is None else dict(M.summary_ref(summ), values=summ["values"]),
                chosen_error=err, setups=setups, runs=runs,
                runs_same_summary=len(used) == 1 if runs else None,
                runs_use_chosen=None if summ is None or not runs else
                used == {json.dumps(M.summary_ref(summ), sort_keys=True)}), summ


def decisions_of(drive, summ):
    """Rules T, E, C and F, the reported values and the notices, computed again, with the decisions files."""
    out = dict(computed=None, error=None, files={})
    for name in ("target", "common_tokens"):
        p = M.decision_path(drive, name)
        out["files"][name] = C.read_json(p) if p.exists() else None
    if summ is None:
        out["error"] = "no stage-2 summary"
        return out
    res, err = safe(M.compute_decisions, drive, summ)
    out["error"] = err
    if res is None:
        return out
    out["computed"] = norm(dict(t=res["t"], e=res["e"], c=res["c"], c_error=res["c_error"], f=res["f"],
                                report=res["report"], inputs=res["inputs"]))
    tf, cf = out["files"]["target"], out["files"]["common_tokens"]
    out["target_same"] = None if tf is None else tf.get("value") == norm(res["t"])
    out["common_tokens_same"] = None if cf is None or res["c"] is None else \
        cf.get("value") == norm(dict(E=res["e"], C=res["c"]))
    notes = []
    vals = summ["values"]
    if vals["marked"]:
        notes.append(M.MARKED_NOTE + ": " + ", ".join(f"line {m['line']} ({m['mark']})" for m in vals["marked"]))
    if res["f"]["sd_over"]:
        notes.append(f"rule F's sd is over {res['f']['sd_max']}: {M.SD_NOTE}")
    outside = [line for line, s in res["report"]["switch"].items() if s.get("within") is False]
    if outside:
        notes.append(f"the switch margin's within is false for lines {outside}: {M.SD_NOTE}")
    if res["c"] is None:
        notes.append(f"rule C: {res['c_error']} (a talk)")
    out["notices"] = notes
    return out


def criterion2(dec):
    comp = dec["computed"]
    if comp is None:
        return dict(passed=False, why=dec["error"] or "the three target runs are not complete")
    t, e, c = comp["t"], comp["e"], comp["c"]
    ok = dict(L_star=t is not None and t.get("L_star") is not None,
              E=all(e[str(line)]["E"] is not None for line in (3, 2, 1)),
              T_c=c is not None and c.get("T_c") is not None,
              target_file=dec["target_same"] is True, common_tokens_file=dec["common_tokens_same"] is True)
    return dict(ok, passed=all(ok.values()))


def criterion3(dec):
    comp = dec["computed"]
    f = None if comp is None else comp["f"]
    one = f is not None and all(str(line) in f["last"] for line in (3, 2, 1))
    two = f is not None and all(str(line) in f["raw"] for line in (3, 2, 1)) and f.get("pooled_sd") is not None
    return dict(passed=one and two, rule_F_1=one, rule_F_2=two)


# ----------------------------------------------------------------------------- statecheck, blanks, units, W&B

def statecheck_of(drive):
    waits = []
    for _, rid in M.attempts(drive, M.sc_unit("r")):
        waits += [dict(run_id=rid, file=w.get("file"), matched=w.get("matched"), seconds=w.get("seconds"),
                       reads=w.get("reads")) for w in M.wait_results(drive, rid)]
    recs = [dict(record=r["record_id"], kind=r.get("kind"), criteria=r.get("criteria"), run_ids=r.get("run_ids"),
                 det_report=r.get("det_report"), copied_from=r.get("copied_from"),
                 usage_in_drive_trash=r.get("usage_in_drive_trash"),
                 trashed=((r.get("details") or {}).get("5") or {}).get("trashed"))
            for _, r in M.statecheck_records(drive)]
    return dict(waits=waits, records=recs, last=recs[-1] if recs else None)


def criterion4(sc):
    last = sc["last"]
    crit = None if last is None else last.get("criteria")
    return dict(passed=crit is not None and all(crit.get(str(n)) is True for n in range(1, 6)), record=None if
                last is None else last["record"], criteria=crit)


def blank_failures(drive):
    """The blank rows of every run's state_index.jsonl on Drive with a file that is not ok (todo3.md 置き方の10: they do
    not change the run's end)."""
    out = []
    for p in sorted(Path(drive).glob(f"{I.PREFIX}*/state_index.jsonl")):
        for row in C.read_jsonl(p):
            if row.get("kind") != "blank":
                continue
            bad = [f for f in row.get("files", []) if f.get("result") != "ok"]
            if bad:
                out.append(dict(run_id=p.parent.name, step=row.get("step"), files=bad))
    return out


def session_rows(drive):
    out = []
    for s in TC.sessions(drive):
        out.append(dict(session_id=s["session_id"], closed=s.get("closed"), gpu_kind=s.get("gpu_kind"),
                        gpu_name=s.get("gpu_name"), units=str(M.session_units(s)), per_hour=s.get("per_hour"),
                        purchases=s.get("purchases"), from_other_runtime=bool(s.get("closed_from_other_runtime")),
                        items=[(i["item"], i.get("process_id"), i.get("refused")) for i in s.get("items", [])]))
    return out


def units_of_stages(drive):
    s2, s3 = M.stage2_used(), M.stage3_used(drive)
    total = s2 + s3
    return dict(stage2=str(s2), stage3=str(s3), total=str(total), limit=str(I.STAGE23_STOP),
                passed=total <= Decimal(I.STAGE23_STOP))


def wandb_rows(drive):
    out = {}
    for rid in M.stage3_runs(drive):
        out[rid] = (TC.read_ledger(drive, rid) or {}).get("wandb_status")
    for role in I.RECORD_ROLES:
        for folder, rec in M.records(drive, role):
            out[folder.name] = rec.get("wandb_status")
    return out


def drive_rows(drive):
    """The last drivecheck record (by the time it was written): every run checked and every file matching."""
    recs = sorted((r for _, r in M.records(drive, "drivecheck")), key=lambda r: (r.get("at") or "", r["record_id"]))
    runs = M.stage3_runs(drive)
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


def summarize(drive):
    res = dict(made_at=C.iso(), drive=str(drive), commit=safe(TC.commit)[0], test_mode=C.test_mode())
    units = units_of(drive)
    res["units"] = units
    res["stage2"], summ = stage2_used(drive, units)
    dec = decisions_of(drive, summ)
    res["decisions"] = dec
    res["statecheck"] = statecheck_of(drive)
    res["blank_failures"] = blank_failures(drive)
    res["sessions"] = session_rows(drive)
    res["units_used"] = units_of_stages(drive)
    res["wandb"] = wandb_rows(drive)
    res["drivecheck"] = drive_rows(drive)
    res["criteria"] = {
        "1": criterion1(drive),
        "2": criterion2(dec),
        "3": criterion3(dec),
        "4": criterion4(res["statecheck"]),
        "5": dict(passed=res["units_used"]["passed"], used=res["units_used"]["total"],
                  limit=res["units_used"]["limit"]),
        "6": dict(passed=bool(res["wandb"]) and all(v == "ok" for v in res["wandb"].values())
                  and res["drivecheck"]["passed"],
                  wandb_missing=sorted(k for k, v in res["wandb"].items() if v != "ok"), drive=res["drivecheck"]),
    }
    res["all_passed"] = all(v["passed"] for v in res["criteria"].values())
    return res


# ----------------------------------------------------------------------------- output

def fmt(x):
    if x is None:
        return NOT_YET
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def full(x):
    """A number as recorded, not rounded (the decided values)."""
    return NOT_YET if x is None else str(x)


def markdown(res):
    L = [f"# exp07 TODO3 まとめ ({res['made_at']})", "", f"- Drive: `{res['drive']}`; commit `{res['commit']}`"
         + ("; test mode" if res["test_mode"] else ""), ""]
    L += ["## run", "", "| run | 終わり方 | 試行 | 再開 | 再開を拒まれた |", "|---|---|---|---|---|"]
    for unit, u in sorted(res["units"].items()):
        for a in u["attempts"]:
            L.append(f"| `{a['run_id']}` | {a['status']} | {a['attempt']} | "
                     f"{', '.join(str(r['chosen']) for r in a['resumes']) or '-'} | {len(a['resume_refused']) or '-'} |")
    s2 = res["stage2"]
    L += ["", "## 使った段2の値", ""]
    ch = s2["chosen_now"]
    L.append(f"- 今選ばれる段2のまとめ: {NOT_YET if ch is None else ch['file'] + ' (' + ch['sha256'] + ')'}"
             + (f" ({s2['chosen_error']})" if s2["chosen_error"] else ""))
    for s in s2["setups"]:
        L.append(f"- setup {s['record']} ({s['status']}): {fmt(s['file'])} ({fmt(s['sha256'])})")
    for rid, r in sorted(s2["runs"].items()):
        L.append(f"- `{rid}`: {json.dumps(r['values'], sort_keys=True)}; 出どころ "
                 f"{json.dumps(r['sources'], sort_keys=True)}; 印 {json.dumps(r['marked'], ensure_ascii=False)}")
    L.append(f"- 段3のrunが同じまとめを使った: {fmt(s2['runs_same_summary'])}; 今選ばれるまとめと同じ: "
             f"{fmt(s2['runs_use_chosen'])}")
    dec = res["decisions"]
    L += ["", "## 決めた値（規則T・E・C）と規則F", ""]
    comp = dec["computed"]
    if comp is None:
        L.append(f"- {NOT_YET}" + (f" ({dec['error']})" if dec["error"] else ""))
    else:
        t, e, c, f = comp["t"], comp["e"], comp["c"], comp["f"]
        L.append(f"- $L^*$ = {t['L_star']}（線{t['line']}）; decisions/target.json と同じ: {fmt(dec['target_same'])}")
        for line in ("3", "2", "1"):
            L.append(f"- 線{line}: $L_\\ell$ = {t['lines'][line]['L']}（{t['lines'][line]['version']}）, "
                     f"$E_\\ell$ = {full(e[line]['E'])}（{fmt(e[line]['version'])}, S {full(e[line]['S'])}）")
        L.append(f"- $T_c$ = {fmt(None if c is None else c['T_c'])}（{fmt(None if c is None else c['steps'])} step）; "
                 f"decisions/common_tokens.json と同じ: {fmt(dec['common_tokens_same'])}"
                 + (f"; 規則C: {comp['c_error']}" if comp["c_error"] else ""))
        L.append(f"- 規則F: 参考 {f['reference']}; まとめた標準偏差 {f['pooled_sd']}; "
                 + "; ".join(f"線{line} 平均 {f['raw'][line]['mean']} 標準偏差 {f['raw'][line]['sd']}"
                             for line in ("3", "2", "1"))
                 + f"; {f['sd_max']}を超えた: {f['sd_over']}")
        rep = comp["report"]
        L.append(f"- 報告だけ: 線1の1 stepの時間 {rep['line1_step_s']} s; 0.9995の版 "
                 f"{json.dumps(rep['tau_09995'], sort_keys=True)}; 切り替えの幅 {json.dumps(rep['switch'], sort_keys=True)}")
    for n in dec.get("notices", []):
        L.append(f"- 知らせ: {n}")
    sc = res["statecheck"]
    L += ["", "## statecheck", ""]
    for w in sc["waits"]:
        L.append(f"- statecheck-wait {w['file']}: matched {w['matched']}, {fmt(w['seconds'])} s, {w['reads']} 回")
    for r in sc["records"]:
        L.append(f"- {r['record']} ({r['kind']}): 合格 {json.dumps(r['criteria'], sort_keys=True)}; det との比べ "
                 f"{json.dumps(r['det_report'], sort_keys=True)}"
                 + (f"; usageInDriveTrash の差 {r['usage_in_drive_trash'].get('diff')}"
                    if r.get("usage_in_drive_trash") else ""))
    if not sc["records"]:
        L.append(f"- {NOT_YET}")
    L += ["", "## 置き場を短い中身にする処理の失敗", ""]
    L += [f"- `{b['run_id']}` step {b['step']}: {json.dumps(b['files'])}" for b in res["blank_failures"]] or ["- なし"]
    L += ["", "## ユニット", "", "| セッション | GPU | ユニット | 1時間あたり |", "|---|---|---|---|"]
    for s in res["sessions"]:
        L.append(f"| {s['session_id']} | {fmt(s['gpu_kind'])} | {s['units']} | "
                 f"{fmt((s['per_hour'] or {}).get('units_per_hour'))} |")
    u = res["units_used"]
    L.append(f"\n- 段2の累計 {u['stage2']} + 段3の累計 {u['stage3']} = {u['total']}（上限 {u['limit']}）")
    L += ["", "## W&B と drivecheck", ""]
    missing = sorted(k for k, v in res["wandb"].items() if v != "ok")
    L.append(f"- W&B: {len(res['wandb']) - len(missing)} / {len(res['wandb'])} が ok" + (
        f"; ok でない: {', '.join(missing)}" if missing else ""))
    d = res["drivecheck"]
    L.append(f"- 最後の drivecheck: {fmt(d['record'])}; 確かめていないrun {d['not_checked']}; 一致しないファイル {d['bad']}")
    L += ["", "## 合格基準", ""]
    for k, v in res["criteria"].items():
        extra = {kk: vv for kk, vv in v.items() if kk != "passed"}
        L.append(f"- {k}: {'満たす' if v['passed'] else '満たさない'} "
                 f"{json.dumps(extra, ensure_ascii=False, sort_keys=True, default=str)}")
    L.append(f"\n- すべて満たす: {res['all_passed']}")
    return "\n".join(L) + "\n"


def write_outputs(drive, res):
    folder = Path(drive) / "check"
    stamp = C.compact()
    base = folder / f"todo3_{stamp}"
    k = 1
    while base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        k += 1
        base = folder / f"todo3_{stamp}_{k}"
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
