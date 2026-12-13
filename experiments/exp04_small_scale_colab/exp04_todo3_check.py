"""The measured values and the pass criterion of exp04 TODO3 (todo/todo3.md revisions 1 and 2). Standard library only.

    python -u exp04_todo3_check.py [--drive <dir>] [--out <dir>] [--todo2-check <file>]

Reads every TODO3 trial on Drive (or, on the Mac, a copy of the Drive folder) and writes <out>/todo3_base_<UTC
time>.json and .md (default <drive>/check; an earlier output is never replaced), then prints the Markdown. Per trial:
- the GPU it ran on, its name and memory.total from the record (todo3.md revision 2: one of the four A100s);
- TODO2's measured values, by exp04_todo2_check.measure unchanged: compile, the time per step over steps 51 to the
  last val step (#37's train_time, so the estimates are inside it), the vals' times, the memory, the val losses;
- the time of the whole run: from the process start to the end of the last val;
- the eight estimate points from cbs_train.jsonl and cbs_events.jsonl: status, valid or not (todo3.md revision 1
  "合格基準"), the reasons of a no_estimate, the forms whose value is null, per form (up, lo, d0t0, dit0) the
  denominator D with B_core and B_muonh = kappa_w B_core, S1 (d0, di), B_simple, kappa, and the seconds;
- the time per step without the estimates: the window's seconds less the seconds the record took at the points
  inside it (the collector's build, its sums after each microbatch, the record before opt.step()). The waits of the
  synchronizations after each microbatch at a point are listed but not subtracted: the GPU works during them.
The target val loss (todo3.md "目標val lossの決め方") is computed from the complete trial only: the val loss at its last
step as the log prints it, + 0.01, with 5 decimals, in decimal arithmetic. TODO2's b524k (step time, memory, and its
estimate of a run of 400,000,000 tokens) comes from the newest TODO2 check output (--todo2-check to name another).
TODO2's GPU comes from the record of that b524k trial beside the check output (<todo2 drive>/check/<file> ->
<todo2 drive>/<run_id>/ledger.json), or, when that record is not there, it is the one GPU TODO2's start accepted
(env_probe --expect-a100: A100-SXM4-40GB, 40,960 MiB); the output names the source. When the trial's GPU is not
TODO2's, the comparison says so: its differences are between two GPUs, and the time the estimate record adds is a
reference value (todo3.md revision 2).
The pass criterion: a complete trial to step 763, its eight points valid, and the target computed.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402  (its measure, unchanged)
import todo3_common as T  # noqa: E402

OUT_PREFIX = "todo3_base_"
TODO2_RUN = "b524k"                # TODO2's run at the same batch
TODO2_TOKENS = 400_000_000         # TODO2's estimate of a run of 763 steps at batch 524,288
FORMS = ("up", "lo", "d0t0", "dit0")   # scripts/track3_cbs_probe.py FORMS (the tests check it)
S1_FORMS = ("d0", "di")                # scripts/track3_cbs_probe.py S1_FORMS
MIB = 1 << 20


def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def no_estimate_reasons(row):
    """The reasons Algorithm 1 gave for not updating at a no_estimate point, each once."""
    out = []
    for a in (row.get("alg1") or {}).values():
        for r in (a or {}).get("reasons") or []:
            if r not in out:
                out.append(r)
    return out


def point_values(row):
    """The values of one cbs_train row that the check lists (tokens; the denominators and kappa as recorded)."""
    est = row.get("estimates") or {}
    muonh, s1, simple = est.get("muonh") or {}, est.get("s1") or {}, est.get("simple") or {}
    forms = {f: dict(D=(muonh.get(f) or {}).get("D"), b_core_tokens=(muonh.get(f) or {}).get("b_core_tokens"),
                     b_muonh_tokens=(muonh.get(f) or {}).get("b_muonh_tokens"), note=(muonh.get(f) or {}).get("note"))
             for f in FORMS}
    s1v = {f: dict(D=(s1.get(f) or {}).get("D"), b_s1_tokens=(s1.get(f) or {}).get("b_s1_tokens"),
                   note=(s1.get(f) or {}).get("note")) for f in S1_FORMS}
    kappa = row.get("kappa") or {}
    return dict(
        forms=forms, null_forms=[f for f in FORMS if forms[f]["b_core_tokens"] is None],
        s1=s1v, null_s1=[f for f in S1_FORMS if s1v[f]["b_s1_tokens"] is None],
        simple=dict(b_simple_tokens=simple.get("b_simple_tokens"),
                    b_simple_corr_tokens=simple.get("b_simple_corr_tokens"), corr_note=simple.get("corr_note")),
        kappa_w=est.get("kappa_w", kappa.get("kappa_w")),
        kappa_stationary=est.get("kappa_stationary", kappa.get("kappa_stationary")),
        width=est.get("width"), radial=est.get("radial"), B_tokens=row.get("B_tokens"), R=row.get("R"),
        b=row.get("b"), n_matrices=len(row.get("matrices") or []), ns_matrices=len(row.get("ns") or []))


def estimate_points(folder, run):
    """The planned points of a trial, in order, and what the records hold beside them."""
    folder = Path(folder)
    rows, bad = T.read_jsonl(folder / T.CBS_TRAIN)
    events, ebad = T.read_jsonl(folder / T.CBS_EVENTS)
    by_step, extra = {}, []
    for r in rows:
        if r.get("step") in run.cbs_steps and r.get("step") not in by_step:
            by_step[r["step"]] = r
        else:
            extra.append(r.get("step"))
    batch = {e["step"]: e for e in events if e.get("kind") == "train_batch" and "step" in e}
    stepped = {e["step"]: e for e in events if e.get("kind") == "train_step" and "step" in e}
    out = []
    for m, s in enumerate(run.cbs_steps, 1):
        r = by_step.get(s)
        ok, why = T.point_valid(r)
        p = dict(step=s, m=m, status=(r or {}).get("status"), valid=ok, why=why, reason=(r or {}).get("reason"),
                 no_estimate_reasons=no_estimate_reasons(r) if r and r.get("status") == "no_estimate" else [],
                 lr_mult=(r or {}).get("lr_mult"), K=(r or {}).get("K"), beta=(r or {}).get("beta"))
        if r is not None:
            p.update(point_values(r))
        sec = (r or {}).get("seconds")
        sec = sec if isinstance(sec, dict) else {}
        eb, es = batch.get(s) or {}, stepped.get(s) or {}
        parts = (num(eb.get("seconds")), num(sec.get("collect")), num(es.get("seconds")))
        p.update(seconds=sec or None, batch_seconds=parts[0], step_seconds=parts[2],
                 sync_seconds=num(es.get("sync_seconds")), event_status=es.get("status"),
                 overhead_s=None if None in parts else sum(parts), batch_sha256=eb.get("sha256"),
                 tokens_before=eb.get("tokens_before"))
        out.append(p)
    summary = K.read_json(folder / T.CBS_SUMMARY) if (folder / T.CBS_SUMMARY).exists() else None
    return dict(points=out, rows_not_planned=extra, bad_lines=dict(train=bad, events=ebad),
                summary_finished=(summary or {}).get("finished"), summary_errors=(summary or {}).get("errors"),
                n_matrices=(summary or {}).get("n_matrices"))


def without_estimates(window, points, batch):
    """The window's time per step less the record's seconds at the points inside it (loop steps first_step - 1 to
    last_step - 1: #37's console prints step s + 1 after loop step s)."""
    if not window or not window.get("steps"):
        return None
    inside = [p for p in points if window["first_step"] - 1 <= p["step"] <= window["last_step"] - 1]
    over = [p["overhead_s"] for p in inside]
    sync = [p["sync_seconds"] for p in inside]
    if None in over:
        return dict(points=len(inside), overhead_s=None, sync_s=None, step_s=None, note="a point lacks its seconds")
    seconds = window["seconds"] - sum(over)
    return dict(points=len(inside), overhead_s=sum(over), sync_s=None if None in sync else sum(sync),
                step_s=seconds / window["steps"] if seconds > 0 else None,
                tokens_per_s=window["steps"] * batch / seconds if seconds > 0 else None)


def measure3(folder, rec):
    """TODO2's measured values of one trial and TODO3's."""
    folder = Path(folder)
    run = T.BY_NAME[rec["name"]]
    m = CHK2.measure(folder, rec)
    m["gpu_name"], m["gpu_memory_total_mib"] = rec.get("gpu_name"), rec.get("gpu_memory_total_mib")
    log, _, _, _ = CHK2.trial_files(folder, rec)
    data = log.read_bytes() if log is not None else b""
    # the log measure reads (the one the record names by SHA-256)
    texts = [t for t in T.val_texts_of(data) if t[1] == run.train_steps]
    m["val_loss_texts"] = [[s, v] for s, _, v in texts]
    last = texts[-1] if texts else None
    m["final_val"] = None if last is None else dict(step=last[0], val_loss=last[2])
    m["diverged"] = T.diverged_point(texts)
    timing = T.T2.read_timing(data)
    vals = {v["step"]: v for v in timing["vals"]}
    start = timing["process_start"]
    m["run_elapsed_s"] = (vals[last[0]]["end"] - start if last is not None and last[0] in vals and start is not None
                          else None)
    m["end_step"] = run.end_step
    m["cbs_config"] = T.cbs_config(data)
    est = estimate_points(folder, run)
    m["estimates"] = est
    m["without_estimates"] = without_estimates(m["window"], est["points"], rec["batch_size"])
    m["points_valid"] = sum(p["valid"] for p in est["points"])
    m["inputs_sha256"] = CHK2.inputs_of(folder)
    for n in T.CBS_FILES:
        if (folder / n).exists():
            m["inputs_sha256"][n] = K.sha256_file(folder / n)
    m["test_mode"] = bool(rec.get("test_mode"))
    return m


TODO2_GPU_SOURCE = "TODO2's start accepted this GPU only (env_probe --expect-a100); the trial's record was not read"


def todo2_gpu(path, trial):
    """TODO2's GPU: from the record of its trial beside its check output (<todo2 drive>/check/<file> ->
    <todo2 drive>/<trial>/ledger.json), else the one GPU TODO2's start accepted."""
    led = Path(path).parent.parent / trial / "ledger.json" if path is not None and trial else None
    if led is not None and led.is_file():
        try:
            rec = K.read_json(led)
        except (OSError, ValueError):
            rec = None
        if isinstance(rec, dict) and rec.get("run_id") == trial:
            return dict(gpu_name=rec.get("gpu_name"), gpu_memory_total_mib=rec.get("gpu_memory_total_mib"),
                        gpu_source=str(led))
    return dict(gpu_name=K.EXPECT_GPU, gpu_memory_total_mib=K.EXPECT_GPU_MIB, gpu_source=TODO2_GPU_SOURCE)


def gpu_comparison(m, ref):
    """The trial's GPU against TODO2's: both, whether they are the same (None if one is not known), and the note."""
    mine = (m.get("gpu_name"), m.get("gpu_memory_total_mib"))
    theirs = (ref.get("gpu_name"), ref.get("gpu_memory_total_mib"))
    same = None if None in mine or None in theirs else mine == theirs
    note = None
    if same is False:
        note = (f"the GPU is not TODO2's ({T.gpu_text(*mine)} here, {T.gpu_text(*theirs)} in TODO2): the differences "
                "with TODO2 are between two GPUs, and the time the estimate record adds is a reference value "
                "(todo3.md revision 2)")
    elif same is None:
        note = "the GPU of this trial or of TODO2 is not known: whether the comparison is on one GPU is not known"
    return dict(gpu_name=mine[0], gpu_memory_total_mib=mine[1], todo2_gpu_name=theirs[0],
                todo2_gpu_memory_total_mib=theirs[1], todo2_gpu_source=ref.get("gpu_source"),
                same_gpu_as_todo2=same, gpu_note=note)


def todo2_reference(path):
    """TODO2's b524k from its check output: the complete trial's step time and memory, and the estimate of a run of
    400,000,000 tokens (763 steps at batch 524,288, vals every 125 steps); and TODO2's GPU (todo2_gpu)."""
    if path is None or not Path(path).exists():
        return dict(file=None if path is None else str(path), note="TODO2's check output was not found",
                    **todo2_gpu(None, None))
    res = K.read_json(path)
    done = [t for t in res.get("trials", []) if t.get("name") == TODO2_RUN and t.get("status") == "complete"]
    t = done[-1] if done else None
    est = (res.get("estimates") or {}).get(TODO2_RUN) or {}
    run = next((r for r in est.get("runs") or [] if r.get("tokens") == TODO2_TOKENS), None)
    return dict(file=str(path), sha256=K.sha256_file(path), trial=t and t.get("run_id"),
                step_s=t and (t.get("window") or {}).get("step_s"),
                torch_max_memory_allocated_mib=t and t.get("torch_max_memory_allocated_mib"),
                nvidia_smi_memory_used_max_mib=t and t.get("nvidia_smi_memory_used_max_mib"),
                run_400m=None if run is None else dict(steps=run["steps"], vals=run["a"]["vals"],
                                                       seconds=run["a"]["seconds"]),
                note=None if t is not None else f"no complete {TODO2_RUN} trial in it",
                **todo2_gpu(path, t and t.get("run_id")))


def diff(a, b):
    return None if a is None or b is None else a - b


def check(drive, todo2_check=None):
    drive = Path(drive)
    trials, measured = [], []
    for rid, rec in T.drive_trials(drive).items():
        if rec is None:
            trials.append(dict(run_id=rid, status="start_failed", note="a folder without ledger.json"))
            continue
        m = measure3(drive / rid, rec)
        measured.append(m)
        trials.append(m)
    if todo2_check is None:
        todo2_check = CHK2.latest_json(T.todo2_drive() / "check") if (T.todo2_drive() / "check").is_dir() else None
    ref = todo2_reference(todo2_check)
    per_run = {}
    for run in T.RUNS:
        mine = [m for m in measured if m["name"] == run.name]
        done = [m for m in mine if m["status"] == "complete"]
        chosen = done[-1] if done else None
        reached = bool(chosen and chosen["last_val_step"] == run.end_step and chosen["final_val"]
                       and chosen["final_val"]["step"] == run.end_step)
        points = chosen["estimates"]["points"] if chosen else []
        invalid = [p["step"] for p in points if not p["valid"]]
        target_text, target = (T.target_val_loss(chosen["final_val"]["val_loss"]) if reached else (None, None))
        cmp = None
        if chosen:
            w, wo = chosen["window"] or {}, chosen["without_estimates"] or {}
            cmp = dict(**gpu_comparison(chosen, ref),
                       step_s=w.get("step_s"), step_s_without_estimates=wo.get("step_s"),
                       todo2_step_s=ref.get("step_s"), step_s_minus_todo2=diff(w.get("step_s"), ref.get("step_s")),
                       run_elapsed_s=chosen["run_elapsed_s"],
                       todo2_run_400m_s=(ref.get("run_400m") or {}).get("seconds"),
                       run_elapsed_minus_todo2_s=diff(chosen["run_elapsed_s"],
                                                      (ref.get("run_400m") or {}).get("seconds")),
                       torch_max_memory_allocated_mib=chosen["torch_max_memory_allocated_mib"],
                       todo2_torch_max_memory_allocated_mib=ref.get("torch_max_memory_allocated_mib"),
                       torch_minus_todo2_mib=diff(chosen["torch_max_memory_allocated_mib"],
                                                  ref.get("torch_max_memory_allocated_mib")),
                       nvidia_smi_memory_used_max_mib=chosen["nvidia_smi_memory_used_max_mib"],
                       todo2_nvidia_smi_memory_used_max_mib=ref.get("nvidia_smi_memory_used_max_mib"),
                       smi_minus_todo2_mib=diff(chosen["nvidia_smi_memory_used_max_mib"],
                                                ref.get("nvidia_smi_memory_used_max_mib")))
        per_run[run.name] = dict(
            trial=chosen and chosen["run_id"], complete_trials=[m["run_id"] for m in done],
            reached_end_step=reached, final_val=chosen and chosen["final_val"],
            target_val_loss=target_text, target_val_loss_float=target,
            points=len(points), points_planned=len(run.cbs_steps), points_valid=sum(p["valid"] for p in points),
            invalid_points=invalid if chosen else None,
            no_estimate=[dict(step=p["step"], reasons=p["no_estimate_reasons"]) for p in points
                         if p["status"] == "no_estimate"],
            null_forms=[dict(step=p["step"], forms=p.get("null_forms", []), s1=p.get("null_s1", []))
                        for p in points if p.get("null_forms") or p.get("null_s1")],
            all_points_valid=bool(points) and len(points) == len(run.cbs_steps) and not invalid,
            consult=bool(invalid), comparison=cmp,
            ok=reached and bool(points) and not invalid and target_text is not None)
    return dict(made_at=K.iso(), commit=K.commit(), drive=str(drive), trials=trials, todo2=ref,
                pass_criterion=dict(per_run=per_run, all=all(p["ok"] for p in per_run.values())),
                test_records=[m["run_id"] for m in measured if m["test_mode"]])


def f(x, digits=1, scale=1.0):
    return "-" if x is None else f"{x * scale:,.{digits}f}"


def g(x):
    """A batch size in tokens, or the reason there is none."""
    return "null" if x is None else f"{x:,.0f}"


def markdown(res):
    out = ["# exp04 TODO3: the base run, the target val loss and the estimates", "",
           f"- made {res['made_at']} at commit {res['commit']} from {res['drive']}",
           "- the time per step is #37's train_time over steps 51 to the last val step; the estimates are inside it",
           "- the GPU of each trial is in the table (todo3.md revision 2: one of the four A100s, SXM4 or PCIe, "
           "40GB or 80GB)",
           f"- TODO2: {res['todo2'].get('file')} ({res['todo2'].get('trial') or res['todo2'].get('note')})", ""]
    if res["test_records"]:
        out += [f"- TEST RECORDS (test_mode): {res['test_records']}", ""]
    out += ["| run_id | status | last val step / end | compile s | step ms | step ms without the estimates "
            "| run s | torch max alloc MiB | nvidia-smi max MiB | points valid | GPU |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in res["trials"]:
        if "batch_size" not in m:
            out.append(f"| {m['run_id']} | {m['status']} | - | - | - | - | - | - | - | - | - |")
            continue
        w, wo = m["window"] or {}, m["without_estimates"] or {}
        out.append(f"| {m['run_id']} | {m['status']} | {m['last_val_step'] if m['last_val_step'] is not None else '-'}"
                   f" / {m['end_step']} | {f(m['compile_s'])} | {f(w.get('step_s'), 1, 1000)} "
                   f"| {f(wo.get('step_s'), 1, 1000)} | {f(m['run_elapsed_s'])} "
                   f"| {f(m['torch_max_memory_allocated_mib'], 0)} | {f(m['nvidia_smi_memory_used_max_mib'], 0)} "
                   f"| {m['points_valid']}/{len(m['estimates']['points'])} "
                   f"| {T.gpu_text(m['gpu_name'], m['gpu_memory_total_mib'])} |")
    for name, p in res["pass_criterion"]["per_run"].items():
        out += ["", f"## {name}: {p['trial'] or 'no complete trial'}", ""]
        if p["final_val"]:
            out += [f"- val loss at step {p['final_val']['step']}: {p['final_val']['val_loss']}",
                    f"- target val loss (+ 0.01, 5 decimals): {p['target_val_loss'] or '-'}"]
        c = p["comparison"]
        if c:
            out += [f"- GPU: {T.gpu_text(c['gpu_name'], c['gpu_memory_total_mib'])}; TODO2: "
                    f"{T.gpu_text(c['todo2_gpu_name'], c['todo2_gpu_memory_total_mib'])} ({c['todo2_gpu_source']})"]
            if c["gpu_note"]:
                out.append(f"- NOTE: {c['gpu_note']}")
            out += [f"- step ms: {f(c['step_s'], 1, 1000)} (without the estimates {f(c['step_s_without_estimates'], 1, 1000)});"
                    f" TODO2 {f(c['todo2_step_s'], 1, 1000)}; difference {f(c['step_s_minus_todo2'], 1, 1000)}",
                    f"- run s: {f(c['run_elapsed_s'])}; TODO2's estimate for 763 steps {f(c['todo2_run_400m_s'])};"
                    f" difference {f(c['run_elapsed_minus_todo2_s'])}",
                    f"- torch max alloc MiB: {f(c['torch_max_memory_allocated_mib'], 0)}; TODO2 "
                    f"{f(c['todo2_torch_max_memory_allocated_mib'], 0)}; difference {f(c['torch_minus_todo2_mib'], 0)}",
                    f"- nvidia-smi max MiB: {f(c['nvidia_smi_memory_used_max_mib'], 0)}; TODO2 "
                    f"{f(c['todo2_nvidia_smi_memory_used_max_mib'], 0)}; difference {f(c['smi_minus_todo2_mib'], 0)}"]
        trial = next((m for m in res["trials"] if m.get("run_id") == p["trial"]), None)
        if trial is None:
            continue
        out += ["", "| step | status | valid | lr mult | kappa_w | B_core up | B_muonh up | B_core lo | B_muonh lo "
                "| B_core d0t0 | B_muonh d0t0 | B_core dit0 | B_muonh dit0 | S1 d0 | S1 di | B_simple "
                "| B_simple corr | record s | overhead s |",
                "|" + "---|" * 19]
        for q in trial["estimates"]["points"]:
            fm, s1, sm = q.get("forms") or {}, q.get("s1") or {}, q.get("simple") or {}
            cells = []
            for form in FORMS:
                v = fm.get(form) or {}
                cells += [g(v.get("b_core_tokens")), g(v.get("b_muonh_tokens"))]
            out.append(f"| {q['step']} | {q['status'] or 'no record'} | {'yes' if q['valid'] else 'no'} "
                       f"| {f(q['lr_mult'], 4)} | {f(q.get('kappa_w'), 5)} | " + " | ".join(cells)
                       + f" | {g((s1.get('d0') or {}).get('b_s1_tokens'))} | {g((s1.get('di') or {}).get('b_s1_tokens'))}"
                       f" | {g(sm.get('b_simple_tokens'))} | {g(sm.get('b_simple_corr_tokens'))} "
                       f"| {f((q['seconds'] or {}).get('total'), 2)} | {f(q['overhead_s'], 2)} |")
        out.append("")
        out.append("B_* in tokens; null: the denominator is 0 or below (no bound). Denominators and the per-matrix "
                   "values are in the JSON.")
    out += ["", "## Pass criterion (todo3.md revision 1)", ""]
    for name, p in res["pass_criterion"]["per_run"].items():
        out += [f"- {name}: complete to step {T.BY_NAME[name].end_step}: {'yes' if p['reached_end_step'] else 'no'} "
                f"(complete trials {p['complete_trials']})",
                f"- {name}: points valid {p['points_valid']}/{p['points_planned']}"
                + (f"; INVALID at steps {p['invalid_points']}: not passed, consult (todo3.md)" if p["consult"] else ""),
                f"- {name}: target val loss computed: {'yes' if p['target_val_loss'] else 'no'}"]
        for q in p["no_estimate"]:
            out.append(f"- {name}: no_estimate at step {q['step']} (valid): {'; '.join(q['reasons']) or '-'}")
        for q in p["null_forms"]:
            out.append(f"- {name}: null at step {q['step']} (valid): forms {q['forms']}, S1 {q['s1']}")
    out.append(f"- passed: {'yes' if res['pass_criterion']['all'] else 'no'}")
    for m in res["trials"]:
        if "batch_size" in m and m["notes"]:
            out.append(f"- {m['run_id']}: notes: {m['notes']}")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    ap.add_argument("--out")
    ap.add_argument("--todo2-check", help="TODO2's check output (JSON); default the newest on Drive")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else T.default_drive()
    out = Path(args.out) if args.out else drive / "check"
    try:
        if not drive.is_dir():
            raise K.ToolError(f"{drive} is not a folder")
        res = check(drive, Path(args.todo2_check) if args.todo2_check else None)
        text = markdown(res)
        out.mkdir(parents=True, exist_ok=True)
        name = OUT_PREFIX + CHK2.stamp()
        paths = [out / f"{name}.json", out / f"{name}.md"]
        existing = [str(q) for q in paths if q.exists()]
        if existing:  # an earlier output is a result: it is never replaced
            raise K.ToolError(f"files exist and are not replaced: {existing}; run the check again a second later")
        K.write_local(paths[0], K.json_text(res), create=True)
        K.write_local(paths[1], text, create=True)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(text)
    print(f"written: {paths[0]}, {paths[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
