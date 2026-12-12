"""The measured values of exp04 TODO2 (todo/todo2.md "測る値", revision 1). Standard library only.

    python -u exp04_todo2_check.py [--drive <dir>] [--out <dir>]

Reads every TODO2 trial on Drive (or, on the Mac, a copy of the Drive folder): its record, its Track 3 log, its
console (torchrun.out) and its nvidia-smi samples (gpu_memory.csv); writes <out>/todo2_timing_<UTC time>.json and .md
(default <drive>/check; an earlier output is never replaced) and prints the Markdown. Per trial:
- compile: from the process start to the end of training step 1 (exp04_timing lines; the step 1 mark is after a
  torch.cuda.synchronize());
- the time per step and tokens/sec over steps 51 to the last val step: #37's train_time at that val line (the vals
  are left out) minus the train_time of the step 50 mark. Without a val line after step 50 (a partial trial), the
  last per-step console line is the end, marked "console (not synced)";
- the same window from the exp04 records alone (the wall time less the vals' own times), and the largest wait
  between #37's barrier and the val's own synchronize: both check that the barrier waited for the GPU;
- the val times: the first (it includes the compile of the eval graph) and the median of the others;
- the largest torch.cuda.max_memory_allocated and nvidia-smi memory.used;
- the val losses, in the JSON only: they decide nothing and are not in the Markdown.
A trial that did not end complete is measured from what its log holds and is marked partial with its status.
The time of one run of 3.0e8, 3.5e8 and 4.0e8 tokens, from the complete trial of each batch (else its latest trial
with a time per step, marked partial): compile + (S - 1) x step + (V - 1) x val, with S = ceil(tokens / batch) steps
and V the vals, step 0 and the last step included, (a) every 125 steps as #37 and (b) every 65,536,000 tokens (125
steps at batch 524,288). compile already holds the first val and the first step.
"""
import argparse
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402
import todo2_common as T  # noqa: E402

WINDOW_FROM = 50                   # steps 1-50 are left out (compile), todo2.md
TOKENS = (300_000_000, 350_000_000, 400_000_000)
VAL_EVERY_TOKENS = 65_536_000      # (b): 125 steps at batch 524,288
MIB = 1 << 20
OUT_PREFIX = "todo2_timing_"


def stamp():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def latest_json(folder):
    """The newest output of the check in folder, or None."""
    found = sorted(Path(folder).glob(f"{OUT_PREFIX}*.json"))
    return found[-1] if found else None


def n_vals(steps, every):
    """The vals of a run of `steps` steps with a val every `every` steps: step 0, each multiple, and the last step."""
    return steps // every + 1 + (1 if steps % every else 0)


def estimate(compile_s, step_s, val_s, batch, tokens):
    steps = math.ceil(tokens / batch)
    if VAL_EVERY_TOKENS % batch:
        raise K.ToolError(f"{VAL_EVERY_TOKENS} tokens is not a whole number of steps at batch {batch}")
    out = dict(tokens=tokens, steps=steps)
    for key, every in (("a", T.VAL_EVERY), ("b", VAL_EVERY_TOKENS // batch)):
        vals = n_vals(steps, every)
        seconds = None
        if None not in (compile_s, step_s, val_s):
            seconds = compile_s + (steps - 1) * step_s + (vals - 1) * val_s
        out[key] = dict(val_every_steps=every, vals=vals, seconds=seconds,
                        minutes=None if seconds is None else seconds / 60)
    return out


def trial_files(folder, rec):
    """The Track 3 log of a trial (the one its record names by SHA-256, else the only one), its console, its samples."""
    logs = LED.log_files(folder)
    want = rec.get("track3_log_sha256")
    log = next((p for p in logs if want and K.sha256_file(p) == want), None)
    if log is None and len(logs) == 1:
        log = logs[0]
    return log, Path(folder) / "torchrun.out", Path(folder) / "gpu_memory.csv", logs


def measure(folder, rec):
    """The measured values of one trial (None where the files do not hold them)."""
    folder = Path(folder)
    batch = rec["batch_size"]
    log_path, console, smi, logs = trial_files(folder, rec)
    m = dict(run_id=rec["run_id"], name=rec["name"], batch_size=batch, status=rec.get("status"),
             partial=rec.get("status") != "complete", stop_step=rec["stop_step"], train_steps=rec["train_steps"],
             log=log_path.name if log_path else None, logs_found=len(logs), notes=[])
    data = log_path.read_bytes() if log_path else b""
    timing = T.read_timing(data)
    log, err, running = (LED.read_trial_log(log_path) if log_path else (None, "no log", None))
    points = log.trials[0].points if log is not None and log.trials else []
    if log is not None and len(log.trials) > 1:
        m["notes"].append(f"{len(log.trials)} trials in the log; the first is measured")
    if err:
        m["notes"].append(f"the log cannot be read: {err}")
    train = T.train_lines(console)
    rows, bad = LED.smi_rows(smi)
    m.update(running_pytorch=running, exp04_args=timing["args"], timing_malformed=timing["malformed"],
             last_val_step=points[-1].step if points else None, last_train_step=train[-1][0] if train else None,
             val_losses=[[p.step, p.val_loss] for p in points])
    if bad and bad != ["missing"]:
        m["notes"].append(f"gpu_memory.csv lines not read: {bad[:5]}")

    # compile
    start, ends = timing["process_start"], timing["step_end"]
    m["compile_s"] = ends[1]["at"] - start if start is not None and 1 in ends else None
    t0 = rec.get("torchrun_start_epoch")
    m["torchrun_start_to_step1_s"] = ends[1]["at"] - t0 if t0 is not None and 1 in ends else None

    # steps 51 to the last val step
    mark = ends.get(WINDOW_FROM)
    vals = {v["step"]: v for v in timing["vals"]}
    after = [p for p in points if p.step > WINDOW_FROM]
    end = None
    if after:
        end = dict(step=after[-1].step, train_time=after[-1].train_time, source="val line (synced)")
    else:
        late = [t for t in train if t[0] > WINDOW_FROM]
        if late:
            end = dict(step=late[-1][0], train_time=late[-1][2], source="console (not synced)")
    m["window"] = None
    if mark is not None and end is not None:
        steps = end["step"] - WINDOW_FROM
        seconds = end["train_time"] - mark["train_time"]
        w = dict(first_step=WINDOW_FROM + 1, last_step=end["step"], steps=steps, seconds=seconds,
                 end_source=end["source"], step_s=seconds / steps if seconds > 0 else None,
                 tokens_per_s=steps * batch / seconds if seconds > 0 else None,
                 seconds_from_records=None, records_minus_train_time_s=None)
        last = vals.get(end["step"]) if end["source"].startswith("val") else None
        if last is not None:
            inner = [v for s, v in vals.items() if WINDOW_FROM < s < end["step"]]
            from_records = last["start"] - mark["at"] - sum(v["end"] - v["start"] for v in inner)
            w.update(seconds_from_records=from_records, records_minus_train_time_s=from_records - seconds)
        m["window"] = w
    elif mark is None:
        m["notes"].append("no step 50 mark: no time per step")

    # the vals
    ordered = [vals[s] for s in sorted(vals)]
    durations = [v["end"] - v["start"] for v in ordered]
    m["val_s"] = [[v["step"], d] for v, d in zip(ordered, durations)]
    m["val_first_s"] = durations[0] if durations else None
    m["val_median_s"] = statistics.median(durations[1:]) if len(durations) > 1 else None
    m["val_count"] = len(durations)
    m["barrier_wait_max_s"] = max((v["start"] - v["clock_stop"] for v in ordered), default=None)

    # memory
    alloc = max((v["max_memory_allocated"] for v in ordered), default=None)
    m["torch_max_memory_allocated_mib"] = None if alloc is None else alloc / MIB
    m["nvidia_smi_memory_used_max_mib"] = max((u for _, u in rows), default=None)
    m["nvidia_smi_samples"] = len(rows)

    # this trial's own length by the same sum, against its elapsed time (a check of the sum)
    w = m["window"]
    if (w and w["step_s"] and m["compile_s"] is not None and m["val_median_s"] is not None and points
            and points[-1].step in vals and start is not None):
        L = points[-1].step
        m["own_predicted_s"] = m["compile_s"] + (L - 1) * w["step_s"] + (n_vals(L, T.VAL_EVERY) - 1) * m["val_median_s"]
        m["own_elapsed_s"] = vals[L]["end"] - start
    else:
        m["own_predicted_s"] = m["own_elapsed_s"] = None
    m["values_complete"] = all(x is not None for x in (
        m["compile_s"], (w or {}).get("step_s"), m["val_first_s"], m["val_median_s"],
        m["torch_max_memory_allocated_mib"], m["nvidia_smi_memory_used_max_mib"])) and bool(
        w and w["end_source"].startswith("val"))
    return m


def inputs_of(folder):
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and (p.name in ("ledger.json", "torchrun.out", "gpu_memory.csv") or p.parent.name == "logs"):
            out[str(p.relative_to(folder))] = K.sha256_file(p)
    return out


def check(drive):
    drive = Path(drive)
    trials, measured = [], []
    for rid, rec in T.drive_trials(drive).items():
        if rec is None:
            trials.append(dict(run_id=rid, status="start_failed", note="a folder without ledger.json"))
            continue
        m = measure(drive / rid, rec)
        m["inputs_sha256"] = inputs_of(drive / rid)
        m["test_mode"] = bool(rec.get("test_mode"))
        measured.append(m)
        trials.append(m)
    estimates, passes = {}, {}
    for run in T.RUNS:
        mine = [m for m in measured if m["name"] == run.name]
        done = [m for m in mine if m["status"] == "complete"]
        usable = [m for m in mine if (m["window"] or {}).get("step_s")]
        chosen = done[-1] if done else (usable[-1] if usable else None)
        passes[run.name] = dict(complete=[m["run_id"] for m in done],
                                ok=bool(done) and done[-1]["values_complete"] and done[-1]["last_val_step"] == run.stop_step)
        if chosen is None:
            estimates[run.name] = dict(trial=None)
            continue
        step_s = (chosen["window"] or {}).get("step_s")
        estimates[run.name] = dict(
            trial=chosen["run_id"], status=chosen["status"], partial=chosen["partial"], batch_size=run.batch_size,
            compile_s=chosen["compile_s"], step_s=step_s, val_s=chosen["val_median_s"],
            runs=[estimate(chosen["compile_s"], step_s, chosen["val_median_s"], run.batch_size, n) for n in TOKENS])
    return dict(made_at=K.iso(), commit=K.commit(), drive=str(drive), trials=trials, estimates=estimates,
                pass_criterion=dict(per_run=passes, all=all(p["ok"] for p in passes.values())),
                test_records=[m["run_id"] for m in measured if m["test_mode"]])


def f(x, digits=1, scale=1.0):
    return "-" if x is None else f"{x * scale:,.{digits}f}"


def markdown(res):
    out = ["# exp04 TODO2: measured values", "",
           f"- made {res['made_at']} at commit {res['commit']} from {res['drive']}",
           "- partial: the trial did not end complete; its values come from what its log holds (todo2.md revision 1)",
           "- val losses are recorded in the JSON only; they decide nothing", ""]
    if res["test_records"]:
        out += [f"- TEST RECORDS (test_mode): {res['test_records']}", ""]
    out += ["| run_id | status | partial | batch | last val step / stop | compile s | step ms | tokens/s "
            "| window end | val s (1st) | val s (median, 2nd+) | torch max alloc MiB | nvidia-smi max MiB |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in res["trials"]:
        if "batch_size" not in m:
            out.append(f"| {m['run_id']} | {m['status']} | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        w = m["window"] or {}
        out.append(f"| {m['run_id']} | {m['status']} | {'partial' if m['partial'] else 'no'} | {m['batch_size']:,} "
                   f"| {m['last_val_step'] if m['last_val_step'] is not None else '-'} / {m['stop_step']} "
                   f"| {f(m['compile_s'])} | {f(w.get('step_s'), 1, 1000)} | {f(w.get('tokens_per_s'), 0)} "
                   f"| {w.get('end_source', '-')} | {f(m['val_first_s'])} | {f(m['val_median_s'])} "
                   f"| {f(m['torch_max_memory_allocated_mib'], 0)} | {f(m['nvidia_smi_memory_used_max_mib'], 0)} |")
    out += ["", "## Time of one run (compile + training + vals), minutes", "",
            "| batch | from | tokens | steps | (a) vals every 125 steps: vals, min "
            "| (b) vals every 65,536,000 tokens: vals, min |", "|---|---|---|---|---|---|"]
    for name, e in res["estimates"].items():
        if e["trial"] is None:
            out.append(f"| {name} | no trial with a time per step | - | - | - | - |")
            continue
        src = e["trial"] + (f" (partial, {e['status']})" if e["partial"] else "")
        for r in e["runs"]:
            out.append(f"| {e['batch_size']:,} | {src} | {r['tokens']:,} | {r['steps']:,} "
                       f"| {r['a']['vals']}, {f(r['a']['minutes'])} | {r['b']['vals']}, {f(r['b']['minutes'])} |")
    out += ["", "## Checks", ""]
    for name, p in res["pass_criterion"]["per_run"].items():
        out.append(f"- {name}: reached its stop step complete with every measured value: {'yes' if p['ok'] else 'no'}"
                   f" (complete trials {p['complete']})")
    out.append(f"- both runs: {'yes' if res['pass_criterion']['all'] else 'no'}")
    for m in res["trials"]:
        w = (m.get("window") or {})
        if "batch_size" not in m:
            continue
        out.append(f"- {m['run_id']}: window from the exp04 records minus #37's train_time "
                   f"{f(w.get('records_minus_train_time_s'), 3)} s; largest wait after the barrier "
                   f"{f(m['barrier_wait_max_s'], 1, 1000)} ms; this trial by the sum {f(m['own_predicted_s'])} s, "
                   f"elapsed {f(m['own_elapsed_s'])} s" + (f"; notes: {m['notes']}" if m["notes"] else ""))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else T.default_drive()
    out = Path(args.out) if args.out else drive / "check"
    try:
        if not drive.is_dir():
            raise K.ToolError(f"{drive} is not a folder")
        res = check(drive)
        text = markdown(res)
        out.mkdir(parents=True, exist_ok=True)
        name = OUT_PREFIX + stamp()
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
