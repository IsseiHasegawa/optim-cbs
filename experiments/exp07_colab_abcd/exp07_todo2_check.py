"""exp07 TODO2's summary (todo/todo2.md, approved 2026-12-24: "決め方" A to H, "線1のpolar", "テスト", "合格基準",
"費用と上限"; the part 11 request of 2026-12-24, sec. 3.2), from the records on Drive. Standard library only; reads,
never changes a record or a decision.

    python -u exp07_todo2_check.py [--drive <dir>]

Writes MyDrive/optim-cbs/exp07/todo2/check/todo2_<UTC>.json and .md (a name already there is never written over) and
prints the .md. For each unit it uses the last attempt (an interrupted attempt is counted in the attempts, its values
are not used). What is not there yet is shown as "まだない".

The rules are todo2_rules' (the values in decisions/<name>.json are shown, and each is computed again from the records
and compared): A (the least of the 15 versions in the last step's row), B and C (the points added and their reasons),
D (the parabola's center or the best point with its mark), E (the four deltas, their mean and the radius), the center
again by the 8 versions of the radius and its mark, F (the multiplier), G (the version of least loss of each run and
whether 0.9995 is added), H (the medians of step_s from step 12 on, their ratio and the mode); the report at 100M
tokens; polar (each method's acceptance 2 and 3 and median time, the chosen method, detcall), postcheck and test 2.
合格基準: 1 every decided run's last attempt complete (nonfinite of the sweeps and the auxiliary runs counted as rule C's
result); 2 the three lines' centers decided and the same when computed again; 3 the multiplier, the radius, the top
tau, the mode and line 1's polar decided (polar complete, and postcheck passed or line 1's sweep run again with the
current method); 4 stage 2's units used at most 48.9; 5 every run and record on W&B and every run's ok copies read back
from Drive as the same (a drivecheck record that checked it, no mismatch or missing file in any).
"""
import argparse
import importlib.util
import json
import sys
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


M = _load("todo2_run", "exp07_todo2_run_tool")
TC, C, I, R = M.TC, M.C, M.I, M.R

NOT_YET = "まだない"


def safe(fn, *args, **kw):
    """(value, None) or (None, the error's text): a summary shows what it cannot compute instead of stopping."""
    try:
        return fn(*args, **kw), None
    except Exception as e:  # noqa: BLE001 - shown in the summary
        return None, f"{type(e).__name__}: {e}"


def units_of(drive):
    out = {}
    for unit in M.all_units(drive):
        status, att, rid, _ = M.unit_state(drive, unit)
        out[unit] = dict(item=M.item_of(unit), status=status, attempt=att, run_id=rid,
                         attempts=[r for _, r in M.attempts(drive, unit)])
        if status == "complete":
            rec, err = safe(M.run_record, drive, rid)
            out[unit]["A_V15"] = None if rec is None else safe(R.score, rec, R.V15)[0]
            out[unit]["error"] = err
    return out


def line_summary(drive, item):
    if not M.item_units(drive, item):
        return None
    act = M.sweep_next_action(drive, item)
    pts = [dict(lr=lr, run_id=p["run_id"], status=p["status"], grid=p["grid"],
                reason=None if p["grid"] else M.first_reason(drive, p)) for lr, p in sorted(act["points"].items())]
    out = dict(item=item, points=pts, next=act["kind"], next_reason=act.get("reason"))
    written = M.read_decision(drive, item)
    computed, err = safe(M.sweep_decision, drive, item, write=False)
    out["decision"] = None if written is None else written["value"]
    out["recomputed_same"] = None if written is None or computed is None else \
        written["value"] == computed["value"]
    out["recompute_error"] = err
    return out


def polar_summary(drive):
    folder, rec = M.last_complete(drive, "polar")
    if rec is None:
        return None
    meas = ((rec.get("parts") or {}).get("measure") or {}).get("result") or {}
    det = ((rec.get("parts") or {}).get("detcall") or {}).get("result") or {}
    return dict(record=rec["record_id"], dump_sha256=(rec.get("dump") or {}).get("sha256"),
                methods=[dict(name=m["name"], accept2=m.get("accept2"), accept3=m.get("accept3"),
                              median_s=m.get("median_s")) for m in meas.get("methods", [])],
                chosen=(rec.get("choice") or {}).get("polar_impl"), reason=(rec.get("choice") or {}).get("reason"),
                detcall_impls=rec.get("detcall_impls"), detcall_note=rec.get("detcall_note"),
                detcall=[dict(name=m["name"], raised=m["raised"]) for m in det.get("methods", [])],
                detcall_deterministic=det.get("deterministic"))


def postcheck_summary(drive):
    out = []
    for folder, rec in M.records(drive, "postcheck"):
        out.append(dict(record=rec["record_id"], status=rec.get("status"), polar_impl=rec.get("polar_impl"),
                        passed=rec.get("passed"), next=rec.get("next"),
                        runs={p: dict(passed=v.get("passed"), failed2=v.get("failed2"), failed3=v.get("failed3"))
                              for p, v in (rec.get("parts") or {}).items()}))
    return out


def decision_with_check(drive, name, fn):
    written = M.read_decision(drive, name)
    computed, err = safe(fn, drive, write=False)
    return dict(value=None if written is None else written["value"],
                detail=None if written is None else {k: v for k, v in written.items()
                                                    if k not in ("value", "name", "kind")},
                recomputed_same=None if written is None or computed is None else written["value"] == computed["value"],
                recompute_error=err)


def session_rows(drive):
    out = []
    for s in TC.sessions(drive):
        out.append(dict(session_id=s["session_id"], closed=s.get("closed"), gpu_kind=s.get("gpu_kind"),
                        gpu_name=s.get("gpu_name"), units=str(M.session_units(s)), per_hour=s.get("per_hour"),
                        purchases=s.get("purchases"), from_other_runtime=bool(s.get("closed_from_other_runtime")),
                        items=[(i["item"], i["process_id"]) for i in s.get("items", [])]))
    return out


def wandb_rows(drive):
    out = {}
    for rid in M.stage2_runs(drive):
        led = TC.read_ledger(drive, rid) or {}
        out[rid] = led.get("wandb_status")
    for role in I.RECORD_ROLES:
        for folder, rec in M.records(drive, role):
            out[folder.name] = rec.get("wandb_status")
    return out


def drive_rows(drive):
    recs = [r for _, r in M.records(drive, "drivecheck")]
    runs = M.stage2_runs(drive)
    checked = {}
    bad = []
    for r in recs:
        for rid, v in (r.get("per_run") or {}).items():
            checked[rid] = checked.get(rid, True) and v["match"]
        bad += [f"{f['run_id']}/{f['file']}: {f['result']} ({r['record_id']})" for f in r.get("files", [])
                if f["result"] != "match"]
    return dict(records=[r["record_id"] for r in recs], runs=len(runs),
                not_checked=[rid for rid in runs if rid not in checked], bad=bad,
                passed=bool(runs) and all(rid in checked and checked[rid] for rid in runs) and not bad)


def criterion1(drive, units, done):
    need = ["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k"]
    rec = M.polar_record(drive)
    if rec is not None and (rec.get("choice") or {}).get("polar_impl") is not None:
        need.append("postcheck")  # todo2.md 線1のpolar: only after the method changed
    if M.postcheck_failed(drive):
        need.append("sweep1cur")
    missing = [i for i in need if i not in done]
    bad = []
    for unit, u in units.items():
        ok = ("complete", "nonfinite") if u["item"] in I.NEXT_RUN_ITEMS else ("complete",)
        if u["status"] not in ok:
            bad.append(f"{u['run_id']}: {u['status']}")
    return dict(passed=not missing and not bad, items_not_done=missing, runs_not_ended_so=bad)


def summarize(drive):
    res = dict(made_at=C.iso(), drive=str(drive), commit=safe(TC.commit)[0], test_mode=C.test_mode())
    units = units_of(drive)
    res["units"] = units
    done = M.done_items(drive)
    res["done"] = sorted(done)
    res["lines"] = {str(line): line_summary(drive, M.line_item(drive, line)) for line in (3, 2, 1)}
    if M.item_units(drive, "sweep1cur") and M.line_item(drive, 1) != "sweep1":
        res["lines"]["1_first"] = line_summary(drive, "sweep1")
    res["test2"] = decision_with_check(drive, "test2", M.test2_decision)
    res["rule_H"] = decision_with_check(drive, "rule_H", M.rule_h_decision)
    res["rule_F"] = decision_with_check(drive, "rule_F", M.rule_f_decision)
    after, err = safe(M.after_sweeps, drive)
    res["after_sweeps"] = after
    res["after_sweeps_error"] = err
    res["polar"] = polar_summary(drive)
    res["postcheck"] = postcheck_summary(drive)
    res["cap_stops"] = [C.read_json(p) for p in sorted(M.decisions_dir(drive).glob("cap_stop_*.json"))] \
        if M.decisions_dir(drive).is_dir() else []
    res["sessions"] = session_rows(drive)
    used = TC.used_so_far(TC.sessions(drive))
    res["units_used"] = str(used)
    res["wandb"] = wandb_rows(drive)
    res["drivecheck"] = drive_rows(drive)
    c1 = criterion1(drive, units, done)
    lines_ok = all(res["lines"][str(line)] is not None and res["lines"][str(line)]["decision"] is not None
                   and res["lines"][str(line)]["recomputed_same"] is True for line in (3, 2, 1))
    pol = res["polar"]
    polar_ok = pol is not None and (
        pol["chosen"] is None or (bool(res["postcheck"]) and res["postcheck"][-1].get("passed") is True)
        or ("sweep1cur" in done))
    c3 = dict(aux_mult=res["rule_F"]["value"] is not None, radius=after is not None,
              tau_top=after is not None, mode=res["rule_H"]["value"] is not None, polar=polar_ok)
    res["criteria"] = {
        "1": c1,
        "2": dict(passed=lines_ok),
        "3": dict(c3, passed=all(c3.values())),
        "4": dict(passed=used <= I.dec(I.STAGE2_STOP), used=str(used), cap=str(I.STAGE2_STOP)),
        "5": dict(passed=bool(res["wandb"]) and all(v == "ok" for v in res["wandb"].values())
                  and res["drivecheck"]["passed"],
                  wandb_missing=sorted(k for k, v in res["wandb"].items() if v != "ok"),
                  drive=res["drivecheck"]),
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


def markdown(res):
    L = [f"# exp07 TODO2 まとめ ({res['made_at']})", "", f"- Drive: `{res['drive']}`; commit `{res['commit']}`"
         + ("; test mode" if res["test_mode"] else ""), f"- 終わった項目: {', '.join(res['done']) or NOT_YET}", ""]
    L += ["## run", "", "| run | 終わり方 | 試行 | A (V15) |", "|---|---|---|---|"]
    for unit, u in sorted(res["units"].items()):
        L.append(f"| `{u['run_id']}` | {u['status']} | {u['attempt']} | {fmt(u.get('A_V15'))} |")
    L += ["", "## 線ごと（規則A〜D）", ""]
    for line in ("3", "2", "1", "1_first"):
        s = res["lines"].get(line)
        if line == "1_first" and s is None:
            continue
        if s is None:
            L.append(f"- 線{line}: {NOT_YET}")
            continue
        d = s["decision"]
        pts = "; ".join(f"{p['lr']} {p['status']}" + ("" if p["grid"] else f" (足した: {p['reason']})")
                        for p in s["points"])
        L.append(f"- {s['item']}: 点 {pts}; 中心 {fmt(None if d is None else d['center'])}, 印 "
                 f"{fmt(None if d is None else d['mark'])}; 計算し直しと同じ: {fmt(s['recomputed_same'])}")
    a = res["after_sweeps"]
    L += ["", "## 規則E〜Hとテスト2", ""]
    L.append(f"- 規則F（補助の倍率）: {fmt((res['rule_F']['value'] or {}).get('mult'))}")
    if a is None:
        L.append(f"- 規則E・G、Eの後の中心: {NOT_YET}" + (f" ({res['after_sweeps_error']})"
                                                         if res["after_sweeps_error"] else ""))
    else:
        L.append(f"- 規則E: Δ {[x['delta'] for x in a['rule_E']['deltas']]}, 平均 {a['rule_E']['mean']}, 半径 "
                 f"{a['rule_E']['radius']}")
        L.append("- Eの後の中心: " + "; ".join(f"線{k} {fmt(v['center'])} ({fmt(v['mark'])})"
                                           for k, v in sorted(a["recentered"].items())))
        L.append(f"- 規則G: {[(x['name'], x['version']) for x in a['rule_G']['runs']]}; 0.9995を足す: "
                 f"{a['rule_G']['add_09995']}")
        L.append(f"- 100M tokenの報告: {json.dumps(a['report_100m'], ensure_ascii=False, sort_keys=True)}")
    h = res["rule_H"]
    L.append(f"- 規則H: モード {fmt((h['value'] or {}).get('mode'))}; t_norm {fmt((h['detail'] or {}).get('t_norm'))}, "
             f"t_det {fmt((h['detail'] or {}).get('t_det'))}, 比 {fmt((h['detail'] or {}).get('ratio'))}")
    t = res["test2"]["value"]
    L.append(f"- テスト2: {NOT_YET if t is None else json.dumps(t, sort_keys=True)}")
    L += ["", "## 線1のpolar", ""]
    p = res["polar"]
    if p is None:
        L.append(f"- {NOT_YET}")
    else:
        for m in p["methods"]:
            L.append(f"- {m['name']}: 受け入れ2 {fmt(m['accept2'])}, 3 {fmt(m['accept3'])}, 中央値 {fmt(m['median_s'])} s")
        L.append(f"- 採った方法: {fmt(p['chosen'])}; detcallの--impls: {p['detcall_impls']}"
                 + (f" ({p['detcall_note']})" if p["detcall_note"] else ""))
        L.append(f"- detcall: {[(m['name'], m['raised']) for m in p['detcall']]}")
    for pc in res["postcheck"]:
        L.append(f"- postcheck {pc['record']}: {pc['status']}, 通った {fmt(pc['passed'])}"
                 + (f"; {pc['next']}" if pc.get("next") else ""))
    for cs in res["cap_stops"]:
        L.append(f"- 上限で止めた: {cs['item']} LR {cs['lr']} ({cs['reason']}), 計 {cs['check']['total']}")
    L += ["", "## ユニット", "", "| セッション | GPU | ユニット | 1時間あたり |", "|---|---|---|---|"]
    for s in res["sessions"]:
        L.append(f"| {s['session_id']} | {fmt(s['gpu_kind'])} | {s['units']} | "
                 f"{fmt((s['per_hour'] or {}).get('units_per_hour'))} |")
    L.append(f"\n- 段2の累計: {res['units_used']}（上限 {I.STAGE2_STOP}）")
    L += ["", "## 合格基準", ""]
    for k, v in res["criteria"].items():
        extra = {kk: vv for kk, vv in v.items() if kk != "passed"}
        L.append(f"- {k}: {'満たす' if v['passed'] else '満たさない'} {json.dumps(extra, ensure_ascii=False, sort_keys=True)}")
    L.append(f"\n- すべて満たす: {res['all_passed']}")
    return "\n".join(L) + "\n"


def write_outputs(drive, res):
    folder = Path(drive) / "check"
    stamp = C.compact()
    base = folder / f"todo2_{stamp}"
    k = 1
    while base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        k += 1
        base = folder / f"todo2_{stamp}_{k}"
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
