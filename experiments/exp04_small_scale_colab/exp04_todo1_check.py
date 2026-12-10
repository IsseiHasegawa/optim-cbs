"""exp04 TODO1: the memory check, the condition to go on after r1 with the cost decision, the curves after r1, the
verdict and the copy of the records into the repository (spec 17-1 sec. 9). Standard library; matplotlib for figures.

On Colab (Drive mounted):
    python -u exp04_todo1_check.py memcheck --run-id <memcheck run_id> [--drive <dir>]
    python -u exp04_todo1_check.py gate [--drive <dir>]
    python -u exp04_todo1_check.py curves --run-id <r1 run_id> --out <dir> [--drive <dir>]
On the Mac (a copy of the Drive folder):
    python exp04_todo1_check.py verdict --drive <copy> --out experiments/exp04_small_scale_colab
    python exp04_todo1_check.py collect --drive <copy> --out experiments/exp04_small_scale_colab/results/todo1_records

The criterion and its constants are those of experiments/exp03_track3_baseline/todo1_check.py, loaded by path and
never rewritten. memcheck (todo1.md step 0.5) uses only the nvidia-smi rows up to the time the tool sent SIGTERM:
largest memory.used <= 39,936 MiB, first reached at least 300 s before that time, and no gap over 15 s from the last
row before the 300 s window to the stop. gate decides once, by a fixed rule (todo1.md revision 5): r1 complete, its
code as committed, its Running PyTorch line 2.14.0+cu130 / CUDA 13.0 / NVIDIA A100-SXM4-40GB, |r1 - 3.278659| /
sqrt(1/1 + 1/10) < 0.004, and the estimate (units used + r1's consumption x 2 + 1 x 2) <= 95; the inputs and the
result go to <drive>/cost_decision.json, which is reused and never recomputed. No val loss is printed by memcheck.
"""
import argparse
import csv
import datetime
import importlib.util
import io
import json
import shutil
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import session as S  # noqa: E402
import todo1_ledger as LED  # noqa: E402

EXP03_CHECK = K.REPO / "experiments" / "exp03_track3_baseline" / "todo1_check.py"
EXP03_CURVES = K.REPO / "experiments" / "exp03_track3_baseline" / "figures" / "todo1_curves.csv"
EXP03_MEAN = Decimal("3.278980")   # exp03 TODO1's three runs (todo1.md), checked from the curves file
ORIGINAL_MEAN = Decimal("3.278659")
GO_ON, STOP_ASK, UNDECIDABLE = "続ける", "止めて諮る", "判定できない（止めて諮る）"
OUTPUTS = dict(runs=Path("results") / "todo1_runs.csv", verdict=Path("results") / "todo1_verdict.json",
               png=Path("figures") / "todo1_curves.png", curves=Path("figures") / "todo1_curves.csv")
_EXP03 = {}


class CheckError(K.ToolError):
    pass


def exp03():
    """experiments/exp03_track3_baseline/todo1_check.py as module exp03_todo1_check; sys.path is restored."""
    if "m" not in _EXP03:
        saved = list(sys.path)
        try:
            spec = importlib.util.spec_from_file_location("exp03_todo1_check", EXP03_CHECK)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.path[:] = saved
        _EXP03["m"] = mod
    return _EXP03["m"]


def round6(x):
    return Decimal(repr(x)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)


# ----------------------------------------------------------------------------- memory check (todo1.md step 0.5)

def memcheck_decision(rec, drive):
    """Every condition of step 0.5 with its value, and the decision: GO_ON, STOP_ASK or UNDECIDABLE."""
    out = dict(run_id=rec["run_id"], status=rec.get("status"), notes=[], conditions={})
    if rec.get("status") != "memcheck_stopped":
        out.update(decision=STOP_ASK, notes=[f"status {rec.get('status')}, memcheck_stopped needed"])
        return out
    stop_text = rec.get("memcheck_stop_time_smi")
    stop = K.parse_smi_time(stop_text)
    path = Path(drive) / rec["run_id"] / "gpu_memory.csv"
    raw, bad = LED.smi_rows(path)
    if bad:
        out["notes"].append(f"{path.name}: lines not read: {bad[:5]}")
    rows = sorted((K.parse_smi_time(t), u) for t, u in raw)
    rows = [(t, u) for t, u in rows if t <= stop]  # only the rows up to the SIGTERM (revision 4)
    if not rows:
        out.update(decision=UNDECIDABLE, notes=out["notes"] + ["no nvidia-smi row before the stop"])
        return out
    window = datetime.timedelta(seconds=K.MEMCHECK_WINDOW_S)
    gap_max = datetime.timedelta(seconds=K.MEMCHECK_MAX_GAP_S)
    largest = max(u for _, u in rows)
    first = min(t for t, u in rows if u == largest)
    start = stop - window
    before = [t for t, _ in rows if t < start]
    inner = [t for t, _ in rows if start <= t]
    points = ([max(before)] if before else []) + inner + [stop]
    gaps = [(b - a) for a, b in zip(points, points[1:])]
    covered = bool(before) or (bool(inner) and inner[0] == start)
    widest = max(gaps) if gaps else None
    c = out["conditions"]
    c["memory_used_max_mib"] = dict(value=largest, limit=K.MEM_LIMIT_MIB, holds=largest <= K.MEM_LIMIT_MIB)
    c["max_first_reached"] = dict(value=first.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3], stop=stop_text,
                                  seconds_before_stop=(stop - first).total_seconds(),
                                  needed=K.MEMCHECK_WINDOW_S, holds=first <= start)
    c["gaps"] = dict(widest_s=widest.total_seconds() if widest else None, limit_s=K.MEMCHECK_MAX_GAP_S,
                     row_before_window=bool(before), rows_in_window=len(inner),
                     holds=covered and all(g <= gap_max for g in gaps))
    out["rows_used"] = len(rows)
    if not covered:
        out["notes"].append("no nvidia-smi row at or before the start of the 300 s window")
    if not c["gaps"]["holds"]:
        out["decision"] = UNDECIDABLE
    elif c["memory_used_max_mib"]["holds"] and c["max_first_reached"]["holds"]:
        out["decision"] = GO_ON
    else:
        out["decision"] = STOP_ASK
    return out


# ----------------------------------------------------------------------------- gate and the cost decision

def line_problems(rec):
    """The Running PyTorch line and the code check of a complete trial (todo1.md: each run's condition to go on)."""
    line = rec.get("running_pytorch") or {}
    out = []
    for key, want in (("torch", K.EXPECT_TORCH), ("cuda", K.EXPECT_CUDA), ("gpu", K.EXPECT_GPU)):
        if line.get(key) != want:
            out.append(f"{rec['run_id']}: Running PyTorch {key} {line.get(key)!r}, {want} expected")
    if rec.get("code_in_log_matches") is not True:
        out.append(f"{rec['run_id']}: code_in_log_matches is {rec.get('code_in_log_matches')}")
    return out


def value_of(drive, rec):
    """The step-3250 val loss read again from the Drive log; it must equal the record's."""
    path = LED.drive_log(drive, rec)
    if path is None:
        raise CheckError(f"{rec['run_id']}: no file under {Path(drive) / rec['run_id']} has the log's SHA-256 "
                         f"{rec.get('track3_log_sha256')}")
    log, err, _ = LED.read_trial_log(path)
    if log is None or len(log.trials) != 1:
        raise CheckError(f"{rec['run_id']}: its log cannot be read as one trial ({err})")
    value = log.trials[0].val(K.TRAIN_STEPS)
    if value is None or value != rec.get("compare_val_loss"):
        raise CheckError(f"{rec['run_id']}: the log gives {value} at step {K.TRAIN_STEPS}, the record "
                         f"{rec.get('compare_val_loss')}")
    return value, log.trials[0]


def test_records(drive):
    out = [rid for rid, rec in K.drive_trials(drive).items() if rec and rec.get("test_mode")]
    out += [f"session {s['session_id']}" for s in K.sessions(drive) if s.get("test_mode")]
    out += [f"stop_and_ask {s.get('at')}" for s in K.stop_and_ask_records(drive) if s.get("test_mode")]
    cost = Path(drive) / "cost_decision.json"
    if cost.exists() and K.read_json(cost).get("test_mode"):
        out.append("cost_decision.json")
    return out


def cost_estimate(drive, r1):
    """The estimate of todo1.md revision 5 with every input."""
    sessions = K.sessions(drive)
    used = S.used_so_far(sessions)
    cons, after, bought = S.trial_consumption(sessions, r1)
    estimate = used + 2 * cons + K.COST_PREP_UNITS * K.COST_SESSIONS_LEFT
    return dict(
        formula="used + r1 consumption x 2 + 1 x 2 (sessions left fixed at 2)", used=str(used),
        r1_run_id=r1["run_id"], r1_units_before=r1["units_before"], r1_end_time=r1.get("end_time"),
        r1_after_reading=after, r1_purchases_between=bought, r1_consumption=str(cons),
        sessions_left=K.COST_SESSIONS_LEFT, prep_units_per_session=K.COST_PREP_UNITS,
        sessions=[dict(session_id=s["session_id"], start=s["readings"][0]["units"] if s.get("readings") else None,
                       latest=sorted(s["readings"], key=lambda r: r["epoch"])[-1]["units"] if s.get("readings")
                       else None, purchases=[p["units_added"] for p in s.get("purchases", [])])
                  for s in sessions],
        estimate=str(estimate), cap=K.COST_CAP_UNITS, within_cap=estimate <= K.COST_CAP_UNITS,
        decided_at=K.iso(), test_mode=K.test_mode())


def gate(drive, write=True, allow_test=False):
    """r1's condition to go on and the cost decision. Returns dict(ok, problems, lines, numbers, cost)."""
    out = dict(ok=False, problems=[], lines=[], numbers=None, cost=None)
    tests = test_records(drive)
    if tests and not allow_test:
        out["problems"].append(f"test records on Drive: {tests}")
        return out
    r1s = [rec for _, _, rec in LED.trials_by_role(drive)["r1"] if rec and rec.get("status") == "complete"]
    if len(r1s) != 1:
        out["problems"].append(f"{len(r1s)} complete r1 trials, 1 needed")
        return out
    r1 = r1s[0]
    out["problems"] += line_problems(r1)
    try:
        value, trial = value_of(drive, r1)
    except CheckError as e:
        out["problems"].append(str(e))
        return out
    g = exp03().gate_value(value)
    g.update(run_id=r1["run_id"], train_time_s=trial.last().train_time,
             gpu_memory_used_max_mib=r1.get("gpu_memory_used_max_mib"))
    out["numbers"] = g
    out["lines"].append(f"{r1['run_id']}: step {K.TRAIN_STEPS} val loss {value:.5f}, diff {g['diff']:+.6f} from "
                        f"{float(exp03().ORIGINAL['mean']):.6f}, statistic {g['statistic']:.5f} (|diff| / sqrt(1/1 + "
                        f"1/10), threshold {exp03().THRESHOLD}); train_time {g['train_time_s']:.3f} s; largest "
                        f"memory.used {g['gpu_memory_used_max_mib']} MiB")
    if not g["holds"]:
        out["problems"].append("r1 differs significantly from #36 (|r1 - original| / sqrt(1/1 + 1/10) >= 0.004)")
    path = Path(drive) / "cost_decision.json"
    if path.exists():
        cost = K.read_json(path)
        out["lines"].append(f"cost decision of {cost.get('decided_at')} reused (never recomputed)")
    elif not write:
        out["problems"].append(f"{path} does not exist: run `exp04_todo1_check.py gate` first")
        return out
    else:
        try:
            cost = cost_estimate(drive, r1)
        except K.ToolError as e:
            out["problems"].append(str(e))
            return out
        K.drive_write(path, K.plain_json_text(cost), create=True)
        out["lines"].append(f"cost decision written to {path}")
    out["cost"] = cost
    within = Decimal(cost["estimate"]) <= K.COST_CAP_UNITS
    out["lines"].append(f"estimate {cost['estimate']} = {cost['formula']}: used {cost['used']}, r1 consumption "
                        f"{cost['r1_consumption']}; cap {K.COST_CAP_UNITS}: "
                        f"{'within' if within else 'over: r2 is refused (stop and ask)'}")
    if not within:
        out["problems"].append(f"the estimate {cost['estimate']} exceeds {K.COST_CAP_UNITS} units")
    out["ok"] = not out["problems"]
    return out


# ----------------------------------------------------------------------------- curves

def exp03_rows():
    with open(EXP03_CURVES) as f:
        return [dict(series=r["series"], step=int(r["step"]), val_loss=float(r["val_loss"]))
                for r in csv.DictReader(f)]


def exp03_means(rows):
    """(exp03's three runs' mean at 3250, original_mean at 3250), each rounded to 6 decimals, checked."""
    ours = [r["val_loss"] for r in rows if r["series"].startswith("exp03-baseline-todo1_") and r["step"] == 3250]
    orig = [r["val_loss"] for r in rows if r["series"] == "original_mean" and r["step"] == 3250]
    if len(ours) != 3 or len(orig) != 1:
        raise CheckError(f"{EXP03_CURVES}: {len(ours)} exp03 runs and {len(orig)} original_mean rows at step 3250")
    mean = sum(Decimal(repr(v)) for v in ours) / 3
    m6 = mean.quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)
    o6 = round6(orig[0])
    if m6 != EXP03_MEAN or o6 != ORIGINAL_MEAN:
        raise CheckError(f"{EXP03_CURVES}: exp03 mean {m6} (3.278980 expected), original_mean {o6} (3.278659 expected)")
    if o6 != round6(float(exp03().ORIGINAL["mean"])):
        raise CheckError("original_mean of the curves file differs from the exp03 constant")
    return mean, Decimal(repr(orig[0]))


def short(series):
    return series.replace(f"{K.GROUP}_", "").replace("exp03-baseline-todo1_", "exp03 ")


def plot(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    band = {}
    for r in rows:
        if r["series"].startswith("original_"):
            band.setdefault(r["step"], {})[r["series"]] = r["val_loss"]
    others = []
    for r in rows:
        if not r["series"].startswith("original_") and r["series"] not in others:
            others.append(r["series"])
    for ax, start in zip(axes, (0, 0.9 * K.TRAIN_STEPS)):
        steps = sorted(s for s in band if s >= start)
        ax.fill_between(steps, [band[s]["original_min"] for s in steps], [band[s]["original_max"] for s in steps],
                        color="0.85", label="#36 public runs, min-max (n=10)")
        ax.plot(steps, [band[s]["original_mean"] for s in steps], color="0.2", lw=1.5, label="#36 public runs, mean")
        for series in others:
            pts = [(r["step"], r["val_loss"]) for r in rows if r["series"] == series and r["step"] >= start
                   and r["val_loss"] is not None]
            exp03_run = series.startswith("exp03-")
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.0 if exp03_run else 1.4, ls="--" if exp03_run
                    else "-", marker="o", ms=2 if exp03_run else 2.8,
                    label=f"{short(series)} (H100, exp03)" if exp03_run else f"{short(series)} (A100 40GB, Colab)")
        ax.axvline(K.TRAIN_STEPS, color="0.5", ls=":", lw=1)
        ax.set_xlabel("step")
        ax.set_ylabel("val loss")
        if start == 0:
            ax.set_ylim(3.2, 4.5)
            ax.set_title(f"{title}: val loss (y axis cut at 4.5)")
        else:
            ax.set_title(f"{title}: last 10% of the steps (dotted: step {K.TRAIN_STEPS})")
        ax.legend(fontsize=7)
        ax.grid(True, color="0.9")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def csv_text(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for row in rows:
        w.writerow({k: ("" if row.get(k) is None else row[k]) for k in fields})
    return buf.getvalue()


def trial_points(drive, rec):
    """The validation points of a trial (a partial one too): from its Drive log when found, else its record."""
    path = LED.drive_log(drive, rec)
    if path is not None:
        log, _, _ = LED.read_trial_log(path)
        if log is not None and log.trials:
            return [(p.step, p.val_loss) for p in log.trials[0].points]
    return [(p[0], p[1]) for p in rec.get("val_points") or []]


def curves(run_id, drive, out):
    rec = K.read_json(Path(drive) / run_id / "ledger.json")
    rows = exp03_rows()
    exp03_means(rows)
    rows += [dict(series=run_id, step=s, val_loss=v) for s, v in trial_points(drive, rec)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / f"{run_id}_curves.csv", out / f"{run_id}_curves.png"]
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        raise CheckError(f"files exist and are not replaced: {existing}")
    with open(targets[0], "x") as f:
        f.write(csv_text(rows, ["series", "step", "val_loss"]))
    plot(rows, targets[1], "#36 Muon, r1 on Colab")
    return targets


# ----------------------------------------------------------------------------- verdict (Mac)

def failed_starts(drive, trials):
    """The Drive folders without ledger.json: starts that failed before torchrun (start_failed, fix 1 of spec 17-1).
    Listed in the verdict, never a reason for no verdict, never an attempt."""
    found = {e["name"]: dict(e, session_id=s["session_id"])
             for s in K.sessions(drive) for e in s.get("start_failed", [])}
    out = {}
    for rid, rec in trials.items():
        if rec is None:
            e = found.get(rid, {})
            out[rid] = dict(name=rid, files_now=K.folder_files(Path(drive) / rid), recorded=bool(e),
                            session_id=e.get("session_id"), found_at=e.get("found_at"), files_when_found=e.get("files"))
    return out


def trial_row(drive, rid, rec, used_ids, failed):
    if rec is None:
        role, attempt = K.parse_run_id(rid)
        f = failed[rid]
        where = f"recorded in session {f['session_id']} at {f['found_at']}" if f["recorded"] else \
            "not recorded in a session (no start came after it)"
        return dict(run_id=rid, role=role, attempt=attempt, status="start_failed", used="no",
                    status_note=f"a Drive folder without ledger.json, torchrun never started; {where}; "
                                f"files {f['files_now']}")
    pts = trial_points(drive, rec)
    return dict(run_id=rid, role=rec.get("trial_role"), attempt=rec.get("attempt"), retry_of=rec.get("retry_of"),
                status=rec.get("status"), status_note=rec.get("status_note"), used="yes" if rid in used_ids else "no",
                runtime_id=rec.get("runtime_id"), session_id=rec.get("session_id"), start_time=rec.get("start_time"),
                end_time=rec.get("end_time") or rec.get("classified_at"), last_step=pts[-1][0] if pts else None,
                compare_val_loss=dict(pts).get(K.TRAIN_STEPS), train_time_s=rec.get("final_train_time_s"),
                gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"), commit=rec.get("protocol_revision"),
                wandb_run=rec.get("wandb_url") or rid)


def no_verdict_reasons(drive, trials, by_role):
    reasons = []
    for p in K.late_finishes(drive):
        reasons.append(("late_finish", f"{p.parent.name}/{p.name}: a closed record met a later end; "
                        f"content: {p.read_text()[:2000]}"))
    for s in K.stop_and_ask_records(drive):
        reasons.append(("stop_and_ask", f"{s.get('at')} {s.get('role')} {s.get('kind')}: {s.get('reasons')}"))
    mc = [rec for _, _, rec in by_role["memcheck"] if rec and rec.get("status") == "memcheck_stopped"]
    if mc:
        d = memcheck_decision(mc[0], drive)
        if d["decision"] != GO_ON:
            reasons.append(("memcheck", f"{mc[0]['run_id']}: {d['decision']} {d['conditions']} {d['notes']}"))
    for rid, rec in trials.items():
        if rec is None:
            continue  # a failed start: listed in the table only (fix 1 of spec 17-1)
        if rec.get("status") in LED.STOP_AND_ASK:
            reasons.append(("status", f"{rid}: {rec['status']} ({rec.get('status_note')})"))
        elif rec.get("status") == "running":
            reasons.append(("status", f"{rid}: still running (not classified)"))
    for role, ts in by_role.items():
        ts = [t for t in ts if t[2] is not None]  # failed starts are not attempts
        if len(ts) > K.MAX_ATTEMPTS:
            reasons.append(("attempts", f"{role}: {len(ts)} attempts"))
        elif len(ts) == K.MAX_ATTEMPTS and all(rec and rec.get("status") == "interrupted" for _, _, rec in ts):
            reasons.append(("attempts", f"{role}: {K.MAX_ATTEMPTS} attempts, all interrupted (the limit)"))
    listed = {rid for s in K.sessions(drive) for rid in s.get("run_ids", [])}
    for rid in sorted(listed - set(trials)):
        reasons.append(("missing_folder", f"{rid} is in a session record but has no Drive folder"))
    cost = Path(drive) / "cost_decision.json"
    if cost.exists():
        c = K.read_json(cost)
        if Decimal(c["estimate"]) > K.COST_CAP_UNITS:
            reasons.append(("cost", f"the estimate {c['estimate']} exceeded {K.COST_CAP_UNITS} (cost_decision.json)"))
    return reasons


def verdict_payload(drive):
    drive = Path(drive)
    tests = test_records(drive)
    if tests:
        raise CheckError(f"test records in {drive}: {tests}; refused")
    trials = K.drive_trials(drive)
    by_role = LED.trials_by_role(drive)
    reasons = no_verdict_reasons(drive, trials, by_role)
    used = {}
    for role in ("r1", "r2", "r3"):
        done = [rec for _, _, rec in by_role[role] if rec and rec.get("status") == "complete"]
        if len(done) > 1:
            raise CheckError(f"{role}: {len(done)} complete trials")
        if done:
            used[role] = done[0]
    if len(used) < 3:
        reasons.append(("incomplete", f"complete trials only for {sorted(used)}; r1, r2 and r3 are needed"))
    values, firsts = {}, {}
    for role, rec in sorted(used.items()):
        probs = line_problems(rec)
        if probs:
            reasons.append(("r1_condition" if role == "r1" else "versions", "; ".join(probs)))
        try:
            values[role], trial = value_of(drive, rec)
            firsts[role] = {s: trial.val(s) for s in (125, 250)}
        except CheckError as e:
            reasons.append(("log", str(e)))
    if "r1" in used and "r1" in values:
        g = exp03().gate_value(values["r1"])
        if not g["holds"]:
            reasons.append(("r1_condition", f"r1 statistic {g['statistic']:.5f} >= {exp03().THRESHOLD}"))
    if len({rec.get("protocol_revision") for rec in used.values()}) > 1 or \
            len({rec.get("code_sha256") for rec in used.values()}) > 1:
        reasons.append(("commit", f"the complete trials ran different commits or code: "
                        f"{[(r['run_id'], r.get('protocol_revision'), r.get('code_sha256')) for r in used.values()]}"))
    if "r1" in used:
        for role in ("r2", "r3"):
            if role in used:
                diff = [k for k in K.VERSION_KEYS
                        if (used[role].get("software") or {}).get(k) != (used["r1"].get("software") or {}).get(k)]
                if diff:
                    reasons.append(("versions", f"{used[role]['run_id']}: {diff} differ from r1"))
    rows = exp03_rows()
    exp03_mean, original_mean = exp03_means(rows)
    if reasons:
        result = dict(verdict="判定なし", values={k: values.get(k) for k in sorted(used)})
    else:
        result = exp03().verdict([values["r1"], values["r2"], values["r3"]])
        result["verdict_ja"] = exp03().JA[result["verdict"]]
        mean = sum(Decimal(repr(v)) for v in result["values"]) / 3
        result["diff_from_exp03_mean"] = float(mean - exp03_mean)
    sessions = K.sessions(drive)
    used_units = S.used_so_far(sessions)
    over = used_units - K.COST_CAP_UNITS
    used_ids = {r["run_id"] for r in used.values()}
    failed = failed_starts(drive, trials)
    table = [trial_row(drive, rid, rec, used_ids, failed) for rid, rec in trials.items()]
    payload = dict(
        script="experiments/exp04_small_scale_colab/exp04_todo1_check.py", script_commit=exp03().script_commit(),
        criterion="|mean - 3.278659| / sqrt(1/3 + 1/10) < 0.004 (exp03 todo1_check.verdict)",
        result=result, no_verdict_reasons=[dict(kind=k, detail=d) for k, d in reasons],
        used={k: v["run_id"] for k, v in sorted(used.items())},
        exp03_mean=str(exp03_mean.quantize(Decimal("0.000001"))),
        original_mean_checked=str(round6(float(original_mean))),
        observations=dict(note="observation only, not used by any judgement", steps={str(s): {
            k: firsts.get(k, {}).get(s) for k in sorted(used)} for s in (125, 250)}),
        units=dict(used_so_far=str(used_units), over_95=str(over) if over > 0 else None,
                   cost_decision=K.read_json(drive / "cost_decision.json") if (drive / "cost_decision.json").exists()
                   else None),
        sessions=[dict(session_id=s["session_id"], runtime_id=s.get("runtime_id"), run_ids=s.get("run_ids"),
                       closed=s.get("closed")) for s in sessions],
        start_failed=list(failed.values()), trials=table)
    curve_rows = rows + [dict(series=rid, step=s, val_loss=v) for rid, rec in trials.items() if rec
                         for s, v in trial_points(drive, rec)]
    return table, payload, curve_rows


def write_verdict(table, payload, curve_rows, out):
    out = Path(out)
    paths = {k: out / p for k, p in OUTPUTS.items()}
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing:
        raise CheckError(f"output files exist and are not replaced: {existing}")
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(paths["runs"], "x") as f:
        f.write(csv_text(table, ["role", "attempt", "run_id", "retry_of", "status", "status_note", "used",
                                 "runtime_id", "session_id", "start_time", "end_time", "last_step", "compare_val_loss",
                                 "train_time_s", "gpu_memory_used_max_mib", "commit", "wandb_run"]))
    with open(paths["verdict"], "x") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n")
    with open(paths["curves"], "x") as f:
        f.write(csv_text(curve_rows, ["series", "step", "val_loss"]))
    plot(curve_rows, paths["png"], "#36 Muon on Colab, every trial")
    return paths


def collect(drive, out):
    """Copy the small records into the repository; an existing file is never replaced."""
    drive, out = Path(drive), Path(out)
    plan = []
    for rid in K.drive_trials(drive):
        folder = drive / rid
        for p in sorted(folder.glob("ledger*.json")) + sorted((folder / "logs").glob("*.txt")):
            plan.append((p, out / rid / p.relative_to(folder)))
        for n in ("gpu_memory.csv", "torchrun.out"):
            if (folder / n).exists():
                plan.append((folder / n, out / rid / n))
    for sub in ("sessions", "stop_and_ask"):
        if (drive / sub).is_dir():
            plan += [(p, out / sub / p.name) for p in sorted((drive / sub).glob("*.json"))]
    if (drive / "cost_decision.json").exists():
        plan.append((drive / "cost_decision.json", out / "cost_decision.json"))
    existing = [str(d) for _, d in plan if d.exists()]
    if existing:
        raise CheckError(f"files exist and are not replaced: {existing[:10]}")
    for src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return [d for _, d in plan]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("memcheck")
    m.add_argument("--run-id", required=True)
    g = sub.add_parser("gate")
    c = sub.add_parser("curves")
    c.add_argument("--run-id", required=True)
    c.add_argument("--out", required=True)
    for p in (m, g, c):
        p.add_argument("--drive")
    v = sub.add_parser("verdict")
    o = sub.add_parser("collect")
    for p in (v, o):
        p.add_argument("--drive", required=True)
        p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd in ("memcheck", "gate", "curves"):
            drive = Path(args.drive) if args.drive else K.default_drive()
            K.require_drive()
            LED.repush_pending()
        if args.cmd == "memcheck":
            rec = K.read_json(drive / args.run_id / "ledger.json")
            if rec.get("test_mode") and not K.test_mode():
                raise CheckError(f"{args.run_id} is a test record")
            d = memcheck_decision(rec, drive)
            for name, cond in d["conditions"].items():
                print(f"{name}: {cond}")
            for n in d["notes"]:
                print(f"note: {n}")
            print(f"decision: {d['decision']}")
            return 0 if d["decision"] == GO_ON else 1
        if args.cmd == "gate":
            res = gate(drive, write=True, allow_test=K.test_mode())
            print("\n".join(res["lines"] + [f"not met: {p}" for p in res["problems"]]))
            print("met: r2 may start" if res["ok"] else "STOP: r2 is not started (stop and ask)")
            return 0 if res["ok"] else 1
        if args.cmd == "curves":
            for p in curves(args.run_id, drive, args.out):
                print(f"wrote {p}")
            return 0
        if args.cmd == "verdict":
            table, payload, curve_rows = verdict_payload(args.drive)
            for p in write_verdict(table, payload, curve_rows, args.out).values():
                print(f"wrote {p}")
            r = payload["result"]
            print(f"verdict: {r.get('verdict_ja', r['verdict'])}")
            for x in payload["no_verdict_reasons"]:
                print(f"  no verdict ({x['kind']}): {x['detail'][:300]}")
            return 0
        for p in collect(args.drive, args.out):
            print(f"copied {p}")
        return 0
    except (K.ToolError, OSError, ValueError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
