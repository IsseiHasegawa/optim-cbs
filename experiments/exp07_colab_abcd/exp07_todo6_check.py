"""exp07 TODO6's summary (todo/todo6.md, approved 2026-12-27: 合格基準 1 to 7; the part 19b request of 2026-12-27,
sec. 4), from the records on Drive. Reads, never changes a record, and never calls the Drive API; it runs on the CPU
runtime (criteria 1, 4 and 6 load todo6_inputs, todo6_rules, todo6_plan and todo6_analysis, so torch, numpy and
matplotlib).

    python -u exp07_todo6_check.py [--root <dir>] [--drive <dir>]

Writes <todo6>/check/todo6_<UTC>.json and .md (a name already there is never written over) and prints the .md. No
value (loss, LR, target, batch, estimate, decision, step, tokens, scale, the branch row, n) goes into the .md or onto
the screen; the JSON also holds the time numbers. What is not there yet is shown as "まだない"; what cannot be read as
"読めない". When gate.json's action is do_not_run, only criteria 1 (its time condition "当たらない") and 5 are judged;
the others read "走らせない（(d)）".

The criteria, as the request's sec. 4 reads them:
1 Order: the existing gate's run_record.json end time, and its wandb_at with wandb_status ok, are before the first
  Figure C training process_start. When the manifest's tool (versions, machine, processor, python and the tools'
  SHA-256) is this runtime's and today's files', the gate is run again with the recorded arguments, --out alone
  changed to a temporary folder, and manifest.json and every output must have the recorded SHA-256; otherwise it is
  not run again and the differences are reported. The inputs' copies have gate.json's SHA-256.
2 GPU tests: for each counted trial, at its commit, before its first training process and for the GPU-kind decision
  newest then, t1 to t4 passed.
3 GPU kind and versions: every GPU process (train, estimate, gputest, the tests' children) has a GPU name of
  GPU_NAMES of the decision's kind; no gpu_kind_*.json after the first training process; the counted trials'
  config.json spec has test null and the normal mode (no determinism, no --no-compile, --state-at-steps or
  --die-at); the GPU setups' torch is 2.14.0+cu130; each counted trial ran at one commit (the list is reported). A
  trial stopped at the cap with no config.json (no record) is judged by its argv and its first spec.json's test.
4 Run ends: every run of the order has a counted trial that ended by a rule (todo6_plan.next_action says done), every
  ask trial is released (leftovers at the cap are reported, not judged); the decisions recomputed with
  todo6_rules.next_batch_adaptive (batch_after, x, m, marks, kept_nonfinite, near_border) and next_batch_ramp
  (batch_after and x) are decisions.jsonl's (a trial stopped at the cap with no record has none to recompute).
5 Drive copy and W&B: no file of drivecheck's is new since the last drivecheck, which found every file matching and
  none it could not check here; every record of todo6_upload_wandb's table but check/ has wandb_status ok; the trash
  was read and found no file (or "当たらない" when no run has its slots written over); per counted trial, no
  mirror-log failure (the numbers of time-written states, failure rows and resume records are in the JSON only).
6 Analysis: the newest existing analysis's runs.json is the summary todo6_plan.runs_summary builds today, run again as
  in criterion 1.
7 Time: the GPU work time is at most the cap; or a cap/ record exists, no training process started after it and the
  trials running at the cap are stopped_at_cap.
Reported as well (numbers in the JSON only): the time by role, its intervals and the processes with no process_end,
the session units and connected time, the GPU names, each trial's end and resumes, the consult flags with their
notes, and each runtime's versions.

Copied from exp07_todo5_check.py and changed (todo6's records): safe, NOT_YET, UNREADABLE, NONE, epoch, run_again,
fmt, js, markdown, write_outputs (todo6's name), main.
"""
import argparse
import importlib.util
import json
import shutil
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


R6 = _load("todo6_run", "exp07_todo6_run_tool")
C = R6.C

NOT_YET = "まだない"
UNREADABLE = "読めない"
NONE = "ない"
NOT_APPLICABLE = "当たらない"
NOT_RUN = "走らせない（(d)）"
EXPECT_TORCH = "2.14.0+cu130"
CONSULT_LINE = "満たさない基準があるので、記録を変えずに相談する"
NOT_NORMAL = ("--deterministic", "--no-compile", "--state-at-steps", "--die-at")


def TC():
    return R6.TC()


def safe(fn, *args, **kw):
    """Copied from exp07_todo5_check.py: (value, None) or (None, the error's text)."""
    try:
        return fn(*args, **kw), None
    except Exception as e:  # noqa: BLE001 - shown in the JSON, its type alone in the .md
        return None, f"{type(e).__name__}: {e}"


def epoch(text):
    return TC().utc_epoch(text)


def first_training_at(t6):
    starts = R6.training_starts(t6)
    return None if not starts else starts[0]["at"]


def tool_now():
    return R6.IN().tool_record()


def tool_differences(man, now):
    """The keys of the manifest's tool that are not this runtime's and today's files'."""
    rec = man.get("tool") or {}
    out = []
    for k in sorted(set(rec) | set(now)):
        if k == "sha256":
            a, b = rec.get(k) or {}, now.get(k) or {}
            out += [dict(item=f"sha256 {f}", same=False) for f in sorted(set(a) | set(b)) if a.get(f) != b.get(f)]
        elif rec.get(k) != now.get(k):
            out.append(dict(item=k, recorded=rec.get(k), now=now.get(k)))
    return out


def run_again(folder, script, rr, man):
    """Copied from exp07_todo5_check.py: the recorded arguments with --out alone changed to a temporary folder;
    manifest.json and every output compared with the recorded SHA-256."""
    args = list(rr["args"])
    i = args.index("--out")
    tmp = R6.new_folder(C.tmp_dir(), prefix="todo6_check_rerun_")
    args[i + 1] = str(tmp / "out")
    try:
        child = R6.R5().run_child([R6.R1().torch_python(), "-u", str(script), *args], tmp, "rerun")
        out = tmp / "out"
        if child["exit_code"] != 0 or not (out / "manifest.json").is_file():
            return dict(ran=True, same=False, exit_code=child["exit_code"])
        differ = [n for n, sha in sorted((man.get("outputs") or {}).items())
                  if not (out / n).is_file() or C.sha256_file(out / n) != sha]
        same_man = C.sha256_file(out / "manifest.json") == rr.get("manifest_sha256")
        return dict(ran=True, same=same_man and not differ, manifest_same=same_man, differ=differ, exit_code=0,
                    seconds=child["seconds"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def rerun_part(folder, script, now):
    rr = C.read_json(Path(folder) / "run_record.json")
    man = C.read_json(Path(folder) / "out" / "manifest.json")
    diffs = tool_differences(man, now)
    if diffs:
        return dict(differences=diffs, rerun="版か道具が違うので、もう一度は走らせない", rerun_same=None), True
    again = run_again(folder, script, rr, man)
    return dict(differences=[], rerun=again, rerun_same=again["same"]), again["same"]


def do_not_run(t6):
    gate = R6.existing_gate(t6)
    return gate is not None and R6.gate_action(gate) == "do_not_run"


# ----------------------------------------------------------------------------- the trials

def light(t6):
    """(gate.json, the decision, {name: trials}) without todo6_plan (statuses only)."""
    gate = R6.existing_gate(t6)
    dec = R6.current_decision(t6)
    if gate is None or dec is None:
        return None, dec, {}
    g = R6.gate_doc(gate)
    return g, dec, R6.attempts_light(t6, g, dec["kind"])


def counted(t6):
    _, _, att = light(t6)
    return R6.counted_trials_light(att)


def decision_at(t6, at):
    """The GPU-kind decision newest at time at (by its at), or None."""
    best = None
    for p in R6.kind_decisions(t6):
        d = C.read_json(p)
        if epoch(d["at"]) <= epoch(at):
            best = dict(d, file=p.name)
    return best


# ----------------------------------------------------------------------------- the criteria

def criterion1(root, t6, now):
    gate = R6.existing_gate(t6)
    if gate is None:
        return dict(passed=False, gate=NOT_YET)
    rr = C.read_json(gate / "run_record.json")
    first = first_training_at(t6)
    out = dict(gate=gate.name, gate_ended_at=rr.get("ended_at"), wandb_status=rr.get("wandb_status"),
               wandb_at=rr.get("wandb_at"), first_training_process_at=first)
    if do_not_run(t6) or first is None:
        out["time_condition"] = NOT_APPLICABLE
        time_ok = True
    else:
        time_ok = rr.get("wandb_status") == "ok" and rr.get("wandb_at") is not None and \
            epoch(rr["ended_at"]) < epoch(first) and epoch(rr["wandb_at"]) < epoch(first)
        out["time_condition"] = time_ok
    part, rerun_ok = rerun_part(gate, R6.RULES_PY, now)
    out.update(part)
    g = R6.gate_doc(gate)
    copy = rr.get("inputs_copy") or {}
    base = Path(t6) / copy.get("folder", "inputs/-")
    inputs = []
    for f in g["inputs"]["files"]:
        p = base / f["path"]
        inputs.append(dict(path=f["path"], match=p.is_file() and C.sha256_file(p) == f["sha256"]))
    out["inputs_copy"] = copy.get("folder")
    out["inputs_match"] = bool(inputs) and all(x["match"] for x in inputs)
    out["inputs_not_matching"] = [x["path"] for x in inputs if not x["match"]]
    out["passed"] = bool(time_ok and rerun_ok and out["inputs_match"])
    return out


def criterion2(t6):
    trials = counted(t6)
    if not trials:
        return dict(passed=False, trials=NOT_YET)
    recs = [(f.name, rr) for f, rr in R6.gputest_records(t6) if rr is not None and rr.get("passed") is True]
    rows = []
    for name, t in trials:
        led = C.read_json(TC().ledger_path(R6.runs_root(t6), t["run_id"]))
        starts = R6.training_starts(t6, t["run_id"])
        if not starts:
            rows.append(dict(run=name, attempt=t["attempt"], passed=False, reason="no training process_start"))
            continue
        at = starts[0]["at"]
        dec = decision_at(t6, at)
        commits = sorted({s.get("commit") for s in led.get("segments") or []})
        have = {}
        for folder, rr in recs:
            if dec is None or rr.get("gpu_kind") != dec["kind"] or rr.get("commit") not in commits:
                continue
            if epoch(rr["started_at"]) < epoch(dec["at"]) or epoch(rr["ended_at"]) > epoch(at):
                continue
            have.setdefault(rr["test"], folder)
        missing = [x for x in R6.TESTS if x not in have]
        ok = dec is not None and len(commits) == 1 and not missing
        rows.append(dict(run=name, attempt=t["attempt"], passed=ok, missing=missing, tests=have,
                         decision=None if dec is None else dec["file"]))
    return dict(passed=all(r["passed"] for r in rows), trials=rows)


def criterion3(t6):
    first = first_training_at(t6)
    bad_names = []
    for r in R6.process_starts(t6):
        if r.get("role") not in ("train", "estimate", "gputest"):
            continue
        dec = decision_at(t6, r["at"])
        kind = None if dec is None else dec["kind"]
        if kind is None or r.get("gpu_name") not in R6.GPU_NAMES[kind]:
            bad_names.append(dict(process=r["process"], role=r.get("role"), gpu_name=r.get("gpu_name"), kind=kind))
    late = []
    if first is not None:
        late = [p.name for p in R6.kind_decisions(t6) if epoch(C.read_json(p)["at"]) > epoch(first)]
    not_normal, commits, missing = [], {}, []
    for name, t in counted(t6):
        folder = R6.runs_root(t6) / t["run_id"]
        led = C.read_json(TC().ledger_path(R6.runs_root(t6), t["run_id"]))
        argv_bad = any(a in NOT_NORMAL for r in R6.training_starts(t6, t["run_id"]) for a in (r.get("argv") or []))
        if R6.record_missing(t6, t["run_id"], t["status"]):
            # no config.json (the part 19c request's sec. 2.2): the argv and the first spec.json's test decide
            missing.append(name)
            spec = R6.cap_trial_spec(t6, led)
            if spec is None or spec.get("test") is not None or argv_bad:
                not_normal.append(name)
        else:
            cfg = C.read_json(folder / "config.json")
            if cfg["spec"].get("test") is not None or (cfg.get("deterministic") or {}).get("enabled") or argv_bad:
                not_normal.append(name)
        commits[name] = sorted({s.get("commit") for s in led.get("segments") or []})
    torch_bad = [r["record_id"] for r in R6.setup_records(t6) if r.get("role") in R6.GPU_KINDS and
                 r.get("status") == "complete" and (r.get("versions") or {}).get("torch") != EXPECT_TORCH]
    one_commit = all(len(v) == 1 for v in commits.values())
    return dict(passed=not bad_names and not late and not not_normal and not torch_bad and one_commit,
                gpu_names_not_of_kind=bad_names, gpu_kind_after_first_training=late, not_normal_mode=not_normal,
                setups_torch_not_expected=torch_bad, commits=commits, record_missing=missing)


def unjson(x):
    """figb_estimate.jsonable's forms back to numbers: {"nan": true}, {"infinite": true[, "sign": "negative"]}."""
    if isinstance(x, dict):
        if x.get("nan"):
            return float("nan")
        if x.get("infinite"):
            return float("-inf") if x.get("sign") == "negative" else float("inf")
    return float("nan") if x is None else float(x)


def recompute(rows, spec):
    """The decisions of decisions.jsonl recomputed by todo6_rules' functions; the rows that differ (their j only)."""
    RU = _load("todo6_rules", "exp07_todo6_rules")
    differ = []
    for d in rows:
        if spec["arm"] == "adapt":
            u = unjson((d.get("values") or {}).get("main_A_U", {}).get("token"))
            nb = RU.next_batch_adaptive(d["batch_before"], u, spec["c3"], spec["B_cap"])
            same = nb["batch"] == d["batch_after"] and nb["x"] == d["x"] and nb["m"] == d["m"] and \
                list(nb["marks"]) == list(d["marks"]) and nb["kept_nonfinite"] == d["kept_nonfinite"] and \
                nb["near_border"] == d["near_border"]
        else:
            nb = RU.next_batch_ramp(d["batch_before"], d["tokens"], spec["c_r"], spec["B_cap"])
            same = nb["batch"] == d["batch_after"] and nb["x"] == d["x"]
        if not same:
            differ.append(d.get("j"))
    return differ


def criterion4(root, t6):
    gate = R6.existing_gate(t6)
    dec = R6.current_decision(t6)
    if gate is None or dec is None:
        return dict(passed=False, gate=NOT_YET if gate is None else gate.name, decision=NOT_YET if dec is None else
                    dec["file"])
    g = R6.check_gate_dict(root, gate)
    att = R6.attempts(t6, g, dec["kind"])
    na = R6.PL().next_action(g, att)
    capped = bool(R6.cap_files(t6))
    asks = [dict(run=n, attempt=t["attempt"], released=t["released"]) for n, ts in att.items() for t in ts
            if t["status"] == "ask"]
    unreleased = [a for a in asks if not a["released"]]
    leftovers = [dict(run=n, attempt=ts[-1]["attempt"], status=ts[-1]["status"]) for n, ts in att.items()
                 if ts[-1]["status"] not in R6.FINISHED and not ts[-1].get("released")]
    differ, missing = {}, []
    for name, t in R6.counted_trials_light(att):
        folder = R6.runs_root(t6) / t["run_id"]
        if t.get("record_missing"):  # no decision was written: nothing to recompute (sec. 2.2 of part 19c)
            missing.append(name)
            continue
        spec = C.read_json(folder / "config.json")["spec"]
        rows = C.read_jsonl(folder / "decisions.jsonl") if (folder / "decisions.jsonl").is_file() else []
        d = recompute(rows, spec)
        if d:
            differ[name] = d
    if capped:
        ends_ok = not [a for a in unreleased if not any(x["run"] == a["run"] and x["attempt"] == a["attempt"]
                                                       for x in leftovers)]
    else:
        ends_ok = na["action"] == "done" and not unreleased
    return dict(passed=bool(ends_ok and not differ), next_action=na["action"], cap_reached=capped,
                asks=asks, unreleased=unreleased, leftovers_at_cap=leftovers if capped else [],
                decisions_differ=differ, record_missing=missing)


def trial_counts(t6, rid):
    folder = R6.runs_root(t6) / rid
    rows = C.read_jsonl(folder / "state_index.jsonl") if (folder / "state_index.jsonl").is_file() else []
    timed = 0
    for r in rows:
        trig = r.get("trigger")
        if r.get("slot") and (trig == "minutes" or isinstance(trig, list) and "minutes" in trig):
            timed += 1
    fails = 0
    sup = folder / "supervisor"
    for p in sorted(sup.glob("mirror_log_*.jsonl")) if sup.is_dir() else []:
        fails += sum(1 for r in C.read_jsonl(p) if r.get("result") != "ok")
    resumes = len(list(folder.glob("config.resume*.json")))
    return dict(time_states=timed, mirror_failures=fails, resume_configs=resumes)


def criterion5(root, t6):
    U = _load("todo6_upload_wandb", "exp07_todo6_upload_wandb")
    recs = []
    for kind, name, path, _ in U.targets(t6):
        if kind == "check":
            continue
        rec = R6.read_json_or_none(path)
        recs.append((name, UNREADABLE if rec is None else rec.get("wandb_status")))
    missing = sorted(n for n, s in recs if s != "ok")
    dcs = sorted((r for r in R6.setup_records(t6) if r.get("role") == "drivecheck"),
                 key=lambda r: r.get("record_id") or "")
    out = dict(wandb_records=len(recs), wandb_not_ok=missing)
    trash = R6.trash_readings(t6)
    if trash:
        found = C.read_json(trash[-1]).get("found")
        out["trash"] = trash[-1].name
        trash_ok = not found and not any(f.get("kind") == "trash_found" for _, f in R6.flags(t6))
    elif not R6.blank_candidates(t6):
        out["trash"] = NOT_APPLICABLE
        trash_ok = True
    else:
        out["trash"] = NOT_YET
        trash_ok = False
    out["trash_ok"] = trash_ok
    per = {}
    for name, t in counted(t6):
        per[name] = trial_counts(t6, t["run_id"])
    out["trials_json_only"] = per
    trials_ok = all(v["mirror_failures"] == 0 for v in per.values())
    out["trials_ok"] = {k: v["mirror_failures"] == 0 for k, v in per.items()}
    if not dcs:
        out.update(drivecheck=NOT_YET, passed=False)
        return out
    last = dcs[-1]
    now_files = {f["file"] for f in R6.drivecheck_targets(root, t6)}
    seen = {f.get("file") for f in last.get("files") or []}
    new = sorted(now_files - seen)
    counts = last.get("counts") or {}
    dc_ok = last.get("checked_all_match") is True and counts.get("mismatch") == 0 and counts.get("missing") == 0 \
        and counts.get("not_checkable_here") == 0
    out.update(drivecheck=last.get("record_id"), drivecheck_counts=counts,
               drivecheck_not_checkable=last.get("not_checkable") or [], files_new_since=new)
    out["passed"] = bool(recs) and not missing and not new and dc_ok and trash_ok and trials_ok
    return out


def criterion6(root, t6, now):
    folder = R6.newest_analysis(t6)
    if folder is None:
        return dict(passed=False, analysis=NOT_YET)
    gate = R6.existing_gate(t6)
    dec = R6.current_decision(t6)
    g = R6.check_gate_dict(root, gate)
    att = R6.attempts(t6, g, dec["kind"])
    doc = R6.PL().runs_summary(R6.runs_root(t6), att, g, dec["kind"], R6.gpu_names_of(t6, att),
                               bool(R6.cap_files(t6)))
    same_runs = C.read_json(folder / "runs.json") == json.loads(C.json_text(doc))
    out = dict(analysis=folder.name, runs_json_same=same_runs)
    part, rerun_ok = rerun_part(folder, R6.ANALYSIS_PY, now)
    out.update(part)
    out["passed"] = bool(same_runs and rerun_ok)
    return out


def criterion7(t6):
    t = R6.gpu_time(t6)
    caps = R6.cap_files(t6)
    out = dict(seconds_json_only=t["seconds"], cap_s=t["cap_s"], cap_records=[p.name for p in caps])
    if not caps:
        out["passed"] = t["seconds"] <= t["cap_s"]
        return out
    cap = C.read_json(caps[0])
    after = [r["process"] for r in R6.training_starts(t6) if epoch(r["at"]) > epoch(cap["at"])]
    stopped = {}
    for rid in cap.get("trials_running") or []:
        led = R6.read_json_or_none(TC().ledger_path(R6.runs_root(t6), rid)) or {}
        stopped[R6.name_of(rid)] = led.get("status")
    ok_stopped = all(s in ("stopped_at_cap",) + tuple(R6.PL_END_OF) for s in stopped.values())
    out.update(training_after_cap=after, trials_at_cap=stopped, passed=not after and ok_stopped)
    return out


# ----------------------------------------------------------------------------- the reports (JSON numbers only)

def time_report(t6):
    t = R6.gpu_time(t6)
    by_role = {}
    rows = R6.process_rows(t6)
    for name, rs in rows.items():
        start = rs[0] if rs and rs[0].get("kind") == "process_start" else None
        if start is None:
            continue
        end = next((r for r in rs if r.get("kind") == "process_end"), rs[-1])
        by_role[start.get("role")] = by_role.get(start.get("role"), 0.0) + max(0.0, epoch(end["at"]) -
                                                                                epoch(start["at"]))
    return dict(seconds=t["seconds"], intervals=t["intervals"], no_process_end=t["no_process_end"],
                by_role_seconds=by_role, cap_s=t["cap_s"])


def sessions_report(t6):
    out = []
    for s in TC().sessions(t6):
        out.append(dict(session_id=s["session_id"], runtime_kind=s.get("runtime_kind"), closed=s.get("closed"),
                        units=str(TC().used_so_far([s])), connected_s=s.get("connected_s")))
    return out


def trials_report(t6):
    out = []
    _, _, att = light(t6)
    for name, ts in att.items():
        for t in ts:
            led = R6.read_json_or_none(TC().ledger_path(R6.runs_root(t6), t["run_id"])) or {}
            end = R6.read_json_or_none(R6.runs_root(t6) / t["run_id"] / "end.json") or {}
            out.append(dict(run=name, attempt=t["attempt"], status=t["status"], end_status=end.get("status"),
                            resumes=len(led.get("resumes") or []), segments=len(led.get("segments") or [])))
    return out


def gpu_names_report(t6):
    return sorted({r.get("gpu_name") for r in R6.process_starts(t6) if r.get("gpu_name")})


def flag_report(t6):
    return [dict(file=p.name, kind=f.get("kind"), name=f.get("name"), attempt=f.get("attempt"), test=f.get("test"),
                 resolved_at=f.get("resolved_at"), note=f.get("note")) for p, f in R6.flags(t6)]


def versions_report(t6):
    out = []
    for r in R6.setup_records(t6):
        v = r.get("versions") or {}
        if v:
            out.append(dict(where=r["record_id"], runtime_id=r.get("runtime_id"), numpy=v.get("numpy"),
                            matplotlib=v.get("matplotlib"), torch=v.get("torch")))
    return out


def summarize(root, t6):
    res = dict(made_at=C.iso(), root=str(root), drive=str(t6), commit=safe(TC().commit)[0], test_mode=C.test_mode())
    now, nerr = safe(tool_now)
    now = now or {}
    res["tool_now"] = dict(now, error=nerr)
    dnr, err = safe(do_not_run, t6)
    res["do_not_run"] = dnr
    crit = {}
    fns = (("1", lambda: criterion1(root, t6, now)), ("2", lambda: criterion2(t6)), ("3", lambda: criterion3(t6)),
           ("4", lambda: criterion4(root, t6)), ("5", lambda: criterion5(root, t6)),
           ("6", lambda: criterion6(root, t6, now)), ("7", lambda: criterion7(t6)))
    for k, fn in fns:
        if dnr and k not in ("1", "5"):
            crit[k] = dict(passed=None, verdict=NOT_RUN)
            continue
        got, e = safe(fn)
        crit[k] = got if got is not None else dict(passed=False, error=e)
    res["criteria"] = crit
    res["all_passed"] = all(v["passed"] for v in crit.values() if v["passed"] is not None)
    for key, fn in (("time", lambda: time_report(t6)), ("sessions", lambda: sessions_report(t6)),
                    ("trials", lambda: trials_report(t6)), ("gpu_names", lambda: gpu_names_report(t6)),
                    ("flags", lambda: flag_report(t6)), ("versions", lambda: versions_report(t6))):
        got, e = safe(fn)
        res[key] = got if got is not None else dict(error=e)
    return res


# ----------------------------------------------------------------------------- output

def fmt(x):
    if x is None:
        return NOT_YET
    return str(x)


def criterion_line(k, v):
    if v.get("passed") is None:
        return f"- {k}: {v.get('verdict', NOT_RUN)}"
    word = "満たす" if v["passed"] else "満たさない"
    if "error" in v:
        return f"- {k}: {word}（{UNREADABLE}: {v['error'].split(':')[0]}）"
    extra = []
    if k == "1":
        extra.append(f"時間の条件 {v.get('time_condition', NOT_YET)}")
        if "rerun_same" in v:
            extra.append("もう一度の走らせ " + ("走らせない（版か道具が違う）" if v["rerun_same"] is None else
                                          "同じ" if v["rerun_same"] else "違う"))
        extra.append(f"入力の写し {'合う' if v.get('inputs_match') else '合わない'}")
    elif k == "2":
        for r in v.get("trials") if isinstance(v.get("trials"), list) else []:
            extra.append(f"{r['run']} 試行 {r['attempt']} {'合格' if r['passed'] else '不合格'}")
        if not isinstance(v.get("trials"), list):
            extra.append(f"試行 {NOT_YET}")
    elif k == "3":
        extra.append(f"GPU名 {'合う' if not v.get('gpu_names_not_of_kind') else '合わない'}")
        extra.append(f"最初の訓練の後の種類の決定 {'ない' if not v.get('gpu_kind_after_first_training') else 'ある'}")
        extra.append(f"普通のモードでないrun {', '.join(v.get('not_normal_mode') or []) or NONE}")
        extra.append(f"commit {json.dumps(v.get('commits'), ensure_ascii=False)}")
        if v.get("record_missing"):
            extra.append(f"記録なし {', '.join(v['record_missing'])}")
    elif k == "4":
        extra.append(f"releaseされていないask {'ない' if not v.get('unreleased') else 'ある'}")
        extra.append(f"上限での残り {'ない' if not v.get('leftovers_at_cap') else 'ある（報告のみ）'}")
        extra.append(f"決定の計算し直し {'合う' if not v.get('decisions_differ') else '合わない'}")
        if v.get("record_missing"):
            extra.append(f"記録なし {', '.join(v['record_missing'])}（計算し直しはなし）")
    elif k == "5":
        extra.append(f"drivecheck {fmt(v.get('drivecheck'))}")
        extra.append(f"W&B {'全部ok' if not v.get('wandb_not_ok') else 'okでないものがある'}")
        tr = v.get("trash")
        extra.append(f"ゴミ箱 {tr if tr in (NOT_APPLICABLE, NOT_YET) else ('なし' if v.get('trash_ok') else 'あり')}")
        for name, ok in sorted((v.get("trials_ok") or {}).items()):
            extra.append(f"{name} {'合格' if ok else '不合格'}")
    elif k == "6":
        extra.append(f"runs.json {'同じ' if v.get('runs_json_same') else '違う' if 'runs_json_same' in v else NOT_YET}")
        if "rerun_same" in v:
            extra.append("もう一度の走らせ " + ("走らせない（版か道具が違う）" if v["rerun_same"] is None else
                                          "同じ" if v["rerun_same"] else "違う"))
    elif k == "7":
        extra.append(f"上限の記録 {'ある' if v.get('cap_records') else 'ない'}")
    return f"- {k}: {word}" + (f"（{'、'.join(extra)}）" if extra else "")


def markdown(res):
    """The summary without a value: states, names and verdicts; the numbers stay in the JSON."""
    L = [f"# exp07 TODO6 まとめ ({res['made_at']})", "", f"- Drive: `{res['drive']}`; commit `{res['commit']}`"
         + ("; test mode" if res["test_mode"] else ""), ""]
    if res.get("do_not_run"):
        L += ["- 図Cは走らせない（(d)）：基準1（時間の条件は当たらない）と5だけを判定する", ""]
    L += ["## 合格基準", ""]
    for k, v in res["criteria"].items():
        L.append(criterion_line(k, v))
    L.append(f"\n- すべて満たす: {res['all_passed']}")
    L += ["", "## 試行（基準ではない）", ""]
    tr = res["trials"]
    L += [f"- {t['run']} 試行 {t['attempt']}: {fmt(t['status'])}（end.json {fmt(t['end_status'])}）"
          for t in (tr if isinstance(tr, list) else [])] or [f"- {NOT_YET}"]
    L += ["", "## GPU", ""]
    gn = res["gpu_names"]
    L.append(f"- {', '.join(gn) if isinstance(gn, list) and gn else NOT_YET}")
    L += ["", "## 相談の印", ""]
    fl = res["flags"]
    L += [f"- {f['file']}: {f['kind']} {fmt(f['name'])}、解いた {fmt(f['resolved_at'])}、note {fmt(f['note'])}"
          for f in (fl if isinstance(fl, list) else [])] or [f"- {NONE}"]
    L += ["", "## 版", ""]
    vs = res["versions"]
    L += [f"- {v['where']}: numpy {fmt(v['numpy'])}, matplotlib {fmt(v['matplotlib'])}, torch {fmt(v['torch'])}"
          for v in (vs if isinstance(vs, list) else [])] or [f"- {NOT_YET}"]
    L += ["", "- 時間、ユニット、接続の時間の数：JSONだけ"]
    if not res["all_passed"]:
        L += ["", CONSULT_LINE]
    return "\n".join(L) + "\n"


def write_outputs(t6, res):
    """Copied from exp07_todo5_check.py (todo6's name)."""
    folder = R6.sub(t6, "check")
    stamp = C.compact()
    base = folder / f"todo6_{stamp}"
    k = 1
    while base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        k += 1
        base = folder / f"todo6_{stamp}_{k}"
    TC().drive_write(base.with_suffix(".json"), C.json_text(res), create=True)
    TC().drive_write(base.with_suffix(".md"), markdown(res), create=True)
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root")
    ap.add_argument("--drive")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else R6.default_root()
    t6 = Path(args.drive) if args.drive else root / "todo6"
    try:
        TC().require_drive()
        res = summarize(root, t6)
        base = write_outputs(t6, res)
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {type(e).__name__}（{e if isinstance(e, C.ToolError) else 'the text is not shown'}）",
              file=sys.stderr)
        return 1
    print(markdown(res))
    print(f"written: {base.name}.json and {base.name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
