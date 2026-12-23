"""exp07 TODO1's summary (todo/todo1.md revision 3, "測ること", "テスト", "決めること", "合格基準"), from the records on
Drive. Standard library only; reads, never changes a record.

    python -u exp07_todo1_check.py [--drive <dir>]

Writes MyDrive/optim-cbs/exp07/todo1/check/todo1_<UTC>.json and .md (a name already there is never written over) and
prints the .md. For each unit of stage 1 it uses the last attempt (an interrupted attempt is counted in the units, its
values are not used). What is not there yet is shown as "まだない".

The rules are todo1.md's, computed as written, in Decimal (28 digits) from the floats' shortest repr:
  - 測ること 1: the median step time over steps 12 and on (step 1 compiles; the next 10 are left out), in each run,
    since a later run of a process may compile again; from timing.jsonl (synchronized) for the timing runs, with the
    MuonH and AdamW steps; for gpucheck, from the console's per-step train_time (torchrun_<k>.out, not synchronized:
    the difference of two steps' values), the total only. That clock stops for the vals, checkpoints, resume states
    and the waits for their copies; the steps that write the training loss (multiples of 100, a synchronize and a wait
    for that file's copy) are left out. Beside it, the synchronized mean from the val rows' train_time_s over the same
    steps, never used to judge; a difference over 1 % is marked (the answer of 2026-12-22). end.json's compiles is
    shown with it.
  - 測ること 5: torch.cuda.max_memory_allocated (end.json) and the largest nvidia-smi memory.used in the run's own time:
    from config.json's started_at (config.resume<n>.json's time for a resumed part) to end.json's ended_at (the kill
    marker's time for the part r ran before its stop).
  - 決めること 1: d over the 6 points (steps 100 to 200 by 20) of the whole val's raw loss; mixing is allowed when
    d_GPU <= d_seed.
  - 決めること 2: Delta_m = L_{1/m} - L_whole from the class sums of the whole val's raw rows at the 18 points; sd with
    n - 1 (the answer of 2026-12-22); the smallest part (1/8, then 1/4, then 1/2) with sd <= 0.001, else the whole.
  - 決めること 3: delta = L(108) - L(153) of the whole val's raw loss of the 3 gpucheck runs; 0.1 when max <= 0.1,
    else 2 max rounded up to a multiple of 0.05.
  - 決めること 1 to 3 when gpucheck_l4 was dropped (start --drop, read from drops.jsonl and the sessions' records,
    which must agree): 1 is todo1.md's "外したときは、本番はA100だけで走らせる" (no mixing); 2 uses the A100's seeds 1
    and 2 (12 points, n - 1 = 11) and 3 the A100's two deltas, by the same rules (todo1.md revision 3). Not dropped
    and no complete L4 gpucheck: 1 to 3 are not yet, with the reason.
  - 決めること 4 (todo1.md revision 5): todo1_items.warmup_violation of every attempt's training loss at its batch
    (todo1_items.run_batch: the run id's, checked against config.json): the moving average over 2,621,440 tokens up to
    26,214,400 tokens (5 steps up to step 50 at 524,288, 40 steps up to step 400 at 65,536).
  - 決めること 5: the setup records' sum of the 17 training files' tokens >= 1.6e9.
  - test 3: deterministic mode (detprobe complete): u1 = u2 and r = u1 bit for bit (every val row's every version's loss
    and class sums, every step's training loss, final_params_sha256); else max |L_r - L_u1| <= max(3 max |L_u2 -
    L_u1|, 0.001) over every val loss; both: r's resume record has the parts' SHA-256 of the state_index row of its
    step, and that row's SHA-256 is the last ok copy of resume/state.pt at that step.
  - test 2 (the part 4 request, sec. 3.5): the latest momtest record, (a) to (c) with their values and verdicts, (d),
    (e) and passed. Test 1's real input is the C of the same dump: a run_id or SHA-256 of test 1 real's dump that is not
    test 2's is marked, never judged.
  - 測ること 7: the latest esttime_p8 and esttime_p32 records, their stages' seconds, the total and the largest GPU
    memory; which microbatch to use is not decided here (todo1.md: the user decides by time and units alone).
  - 測ること 2 (the part 5 request, sec. 1.7): compile_s is end.json's first_step_since_process_start_s of a process's
    first run only (the last segment of its ledger has index 0; a resumed r is the first run of its process); a later
    run of a process counts the runs before it, so its compile_s is null and the value is kept as
    since_process_start_s.
  - 合格基準 1 (the part 5 request, secs. 1.1 and 1.2): every planned run (the dropped ones left out) has its last
    attempt complete, r's killed_for_test3 also counts, and:
      mbfit: m* is the first of 64, 32, 16 whose last attempt is complete; a larger size is met with its reason when
      its last attempt is an oom with the ledger's mbfit_oom_phase train ("学習中のoom（入らない）") and is missing
      otherwise, a smaller one is not needed; with no m* none of the three is met (so criterion 1 holds on mbfit
      exactly when mbfit_from finds its size);
      detprobe: complete, or exception, met with its reason "決定的なモードは使えない（改定2）";
    and 測ること 6 (every session closed with a start and an end reading, and a session of each GPU kind, the kind
    from the session's setup records' probe; a session with no setup record, such as the second L4 VM's when the L4
    session comes first, needs no kind: the answer of 2026-12-23), 7 (both esttime records complete), 8 (a complete
    setup record of each GPU kind with the 21 token counts) and 9 (drive --when gpucheck_before, gpucheck_after and
    l4_start in the drivecheck records' drive_usage) are each named in not_yet until they hold. The L4 session's
    setup, drivecheck and mbfit cannot be dropped, so 6, 8 and 9 need both sessions whatever was dropped.
  - 合格基準 2's test 2 is momtest's passed; test 4 (the part 5 request, sec. 1.4) passes only when the latest complete
    setup record of the A100 and that of the L4 both have test 4 passed; a GPU kind with none is "まだない".
  - 合格基準 3 (the part 5 request, sec. 1.3): the last attempts that ended oom, nonfinite, exception, tool_error,
    data_exhausted or stopped_by_user, leaving out mbfit's oom whose ledger has mbfit_oom_phase train (an oom in a val,
    or with no phase, stays in) and detprobe's exception: todo1_run.ask_problems' rule.
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
from decimal import ROUND_CEILING, Decimal, localcontext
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


TC = _load("todo1_common", "exp07_todo1_common")
C, I = TC.C, TC.I

NOT_YET = "まだない"
ESTTIME_PROBES = ("p8", "p32")
SEQ_LEN, VAL_CLASS_SEQS, VAL_CLASSES = 1024, 1280, 8  # train_exp07's (test 9 compares them)
STEP_SKIP = 11  # 測ること 1: step 1 (the compile) and the 10 after it, in each run (a later run may compile again)
TRAIN_LOG_EVERY = 100  # train_exp07's: its training-loss write (a synchronize and a wait for the copy) is on the clock
SYNC_CHECK_MAX = Decimal("0.01")  # the answer of 2026-12-22: a difference over 1 % is reported, never judged
SD_MAX = Decimal("0.001")
DELTA_KEEP, DELTA_STEP = Decimal("0.1"), Decimal("0.05")
NONDET_FLOOR = Decimal("0.001")
STEP_LINE = re.compile(r"^step:(\d+)/(\d+) train_time:([0-9.]+)s step_avg")
MBFIT_OOM_REASON = "学習中のoom（入らない）"  # the part 5 request, sec. 1.1
DETPROBE_REASON = "決定的なモードは使えない（改定2）"
DRIVE_WHENS = ("gpucheck_before", "gpucheck_after", "l4_start")  # 測ること 9: the notebook's three drive --when


def D(x):
    return Decimal(repr(float(x)))


def text(x):
    return None if x is None else str(x)


# ----------------------------------------------------------------------------- reading the runs

def last_attempts(drive):
    """{unit: dict(run_id, attempt, status, attempts)} of every unit with an attempt."""
    out = {}
    for item in I.ITEMS:
        for unit in I.item_units(item):
            found = TC.attempts(drive, unit)
            if found:
                att, rid = found[-1]
                out[unit] = dict(run_id=rid, attempt=att, status=TC.run_status(drive, rid),
                                 attempts=[dict(attempt=a, run_id=r, status=TC.run_status(drive, r)) for a, r in found])
    return out


def run_files(drive, rid):
    folder = Path(drive) / rid
    end = folder / "end.json"
    cfg = folder / "config.json"
    return dict(folder=folder, end=C.read_json(end) if end.exists() else None,
                config=C.read_json(cfg) if cfg.exists() else None, ledger=TC.read_ledger(drive, rid))


def val_rows(drive, rid):
    return C.read_jsonl(Path(drive) / rid / "val.jsonl")


def whole_raw(rows, step):
    """The first raw version on the whole val (subset_m 1) at step, or None."""
    for r in rows:
        if r["step"] == step and r["subset_m"] == 1 and (r["versions"].get("raw") or None) is not None:
            return r["versions"]["raw"]
    return None


def part_loss(class_sums, m):
    """L_{1/m} from the 8 class sums: the classes r with r mod m = 0 (todo1.md 決めること 2)."""
    classes = [r for r in range(VAL_CLASSES) if r % m == 0]
    return sum((D(class_sums[r]) for r in classes), Decimal(0)) / (len(classes) * VAL_CLASS_SEQS * SEQ_LEN)


def median(xs):
    return statistics.median(xs) if xs else None


# ----------------------------------------------------------------------------- measures

def process_dir(drive, led, k=-1):
    segs = (led or {}).get("segments") or []
    return Path(segs[k]["drive_process_dir"]) if segs else None


def console_steps(drive, rid, led):
    """{step: train_time} of the run's per-step console lines: the run's segment of its command's torchrun output (the
    runs of a command print in turn; a step lower than the one before starts the next run)."""
    pdir = process_dir(drive, led, 0)
    if pdir is None or not (pdir / "process.json").exists():
        return None
    spec = C.read_json(pdir / "process.json")
    for cmd in spec["commands"]:
        if rid in cmd["run_ids"]:
            out = pdir / f"torchrun_{cmd['index']}.out"
            if not out.exists():
                return None
            segments, cur, last = [], {}, 0
            for line in out.read_text(errors="replace").splitlines():
                m = STEP_LINE.match(line.strip())
                if not m:
                    continue
                step, t = int(m.group(1)), float(m.group(3))
                if step <= last:
                    segments.append(cur)
                    cur = {}
                cur[step] = t
                last = step
            segments.append(cur)
            i = cmd["run_ids"].index(rid)
            return segments[i] if i < len(segments) else None
    return None


def step_times(drive, unit, rid, led):
    """測ること 1 for one run."""
    timing = C.read_jsonl(Path(drive) / rid / "timing.jsonl")
    if timing:
        rows = [r for r in timing if r["step"] > STEP_SKIP]
        return dict(source="timing.jsonl (synchronized)", steps=len(rows),
                    step_s=median([r["step_s"] for r in rows]), muonh_s=median([r["muonh_s"] for r in rows]),
                    adamw_s=median([r["adamw_s"] for r in rows]), fwd_bwd_s=median([r["fwd_bwd_s"] for r in rows]),
                    data_s=median([r["data_s"] for r in rows]), ewa_s=median([r["ewa_s"] for r in rows]))
    steps = console_steps(drive, rid, led)
    if not steps:
        return dict(source="console", missing="no per-step console lines")
    # The clock stops for the vals, checkpoints, resume states and their copies' waits, so those are not in a
    # difference; the training-loss write every TRAIN_LOG_EVERY steps is on the clock, so its steps are left out.
    log_steps = sorted(k for k in steps if k > STEP_SKIP and k % TRAIN_LOG_EVERY == 0)
    diffs = [steps[k] - steps[k - 1] for k in sorted(steps)
             if k > STEP_SKIP and k - 1 in steps and k % TRAIN_LOG_EVERY != 0]
    step_s = median(diffs)
    return dict(source="the console's train_time (not synchronized), the total only", steps=len(diffs),
                step_s=step_s, left_out=dict(first_steps=STEP_SKIP, log_steps=log_steps),
                sync_check=sync_check(val_rows(drive, rid), steps, step_s))


def sync_check(rows, steps, step_s):
    """The answer of 2026-12-22: the synchronized mean step time from the val rows' train_time_s over the same steps
    (the first val step after STEP_SKIP to the last), beside the console's median; recorded, never used to judge."""
    tt = {}
    for r in rows:
        if r.get("train_time_s") is not None:
            tt.setdefault(r["step"], r["train_time_s"])
    after = sorted(k for k in tt if k >= STEP_SKIP)
    if len(after) < 2 or step_s is None:
        return dict(status=NOT_YET, reason="fewer than two val rows with train_time_s after the first steps")
    a, b = after[0], after[-1]
    sync_mean = (D(tt[b]) - D(tt[a])) / (b - a)
    console_mean = None if a not in steps or b not in steps else (D(steps[b]) - D(steps[a])) / (b - a)
    rel = (D(step_s) - sync_mean) / sync_mean if sync_mean else None
    return dict(from_step=a, to_step=b, sync_mean_s=text(sync_mean), console_mean_s=text(console_mean),
                console_median_s=text(D(step_s)), rel_diff=text(rel),
                over_1pct=None if rel is None else abs(rel) > SYNC_CHECK_MAX)


def val_times(rows):
    """測ること 3: the rows at the last step by part, each with its seconds and each version's."""
    if not rows:
        return None
    last = max(r["step"] for r in rows)
    out = {}
    for r in rows:
        if r["step"] == last:
            out[f"1/{r['subset_m']}" if r["subset_m"] != 1 else "whole"] = dict(
                seconds=r.get("seconds"), versions={v: (x or {}).get("seconds") for v, x in r["versions"].items()})
    return dict(step=last, parts=out)


def mirror_rows(drive, rid):
    sup = Path(drive) / rid / "supervisor"
    rows = []
    for p in sorted(sup.glob("mirror_log_*.jsonl")) if sup.is_dir() else []:
        rows += C.read_jsonl(p)
    return rows


def ckpt_measures(drive, rid):
    """測ること 4: the checkpoints' and resume states' sizes and times (local write, Drive copy, checksum)."""
    folder = Path(drive) / rid
    ck = C.read_jsonl(folder / "ckpt_index.jsonl")
    st = C.read_jsonl(folder / "state_index.jsonl")
    mr = mirror_rows(drive, rid)
    copies = [r for r in mr if r["file"].startswith("ckpt/")]
    states = [r for r in mr if r["file"] == "resume/state.pt"]

    def stats(rows, key):
        xs = [r[key] for r in rows if r.get(key) is not None]
        return dict(n=len(xs), median=median(xs), max=max(xs) if xs else None)
    return dict(ckpt=dict(local_bytes=stats(ck, "size"), local_seconds=stats(ck, "seconds"),
                          drive_seconds=stats([r for r in copies if r.get("result") == "ok"], "seconds"),
                          copies_ok=sum(1 for r in copies if r.get("result") == "ok"), copies=len(copies)),
                state=dict(local_bytes=stats(st, "bytes"), local_seconds=stats(st, "seconds"),
                           sha256_seconds=stats(st, "sha256_seconds"),
                           drive_seconds=stats([r for r in states if r.get("result") == "ok"], "seconds"),
                           copies_ok=sum(1 for r in states if r.get("result") == "ok"), copies=len(states)),
                mirror_rows=len(mr), mirror_not_ok=[r for r in mr if r.get("result") != "ok"])


def windows(drive, rid, files):
    """The run's own times as [(start epoch, end epoch)]: each part of a resumed run on its own."""
    cfg, end, led = files["config"], files["end"], files["ledger"] or {}
    folder = Path(drive) / rid
    starts = [cfg["started_at"]] if cfg and cfg.get("started_at") else []
    for p in sorted(folder.glob("config.resume*.json")):
        starts.append(C.read_json(p)["resume"]["time"])
    ends = []
    kill = led.get("kill") or {}
    if kill.get("at"):
        ends.append(kill["at"])
    if end and end.get("ended_at"):
        ends.append(end["ended_at"])
    elif led.get("end_time"):
        ends.append(led["end_time"])
    out = []
    for s, e in zip(starts, ends):
        out.append((TC.utc_epoch(s), TC.utc_epoch(e)))
    return out


def smi_rows(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        try:
            rows.append((TC.utc_epoch(parts[0]), int(parts[2]), int(parts[3])))
        except (ValueError, IndexError):
            continue
    return rows


def smi_max(rows, wins):
    """The largest memory.used (MiB) of the rows within the windows (the answer of 2026-12-22), or None."""
    used = [u for t, u, _ in rows if any(a <= t <= b for a, b in wins)]
    return max(used) if used else None


def gpu_memory(drive, rid, files):
    led = files["ledger"] or {}
    rows = []
    for seg in led.get("segments") or []:
        rows += smi_rows(Path(seg["drive_process_dir"]) / "nvidia_smi.csv")
    wins = windows(drive, rid, files)
    end = files["end"] or {}
    return dict(max_memory_allocated=end.get("max_memory_allocated"),
                max_memory_reserved=end.get("max_memory_reserved"),
                nvidia_smi_max_used_mib=smi_max(rows, wins), nvidia_smi_rows=len(rows), windows=len(wins))


# ----------------------------------------------------------------------------- sessions and records

def session_measures(drive, runs):
    out = []
    for s in TC.sessions(drive):
        used = TC.used_so_far([s])
        tokens = 0
        for unit, info in runs.items():
            for a in info["attempts"]:
                led = TC.read_ledger(drive, a["run_id"]) or {}
                for k, seg in enumerate(led.get("segments") or []):
                    if seg.get("session_id") == s["session_id"]:
                        tokens += segment_tokens(drive, a["run_id"], led, k)
        out.append(dict(session_id=s["session_id"], opened_at=s.get("opened_at"), closed_at=s.get("closed_at"),
                        connected_s=s.get("connected_s"), units_used=str(used), tokens_trained=tokens,
                        readings=[dict(kind=r["kind"], units=r["units"], at=r["at"]) for r in s.get("readings", [])],
                        purchases=s.get("purchases", []), drops=s.get("drops", []), closed=s.get("closed")))
    return out


def segment_tokens(drive, rid, led, k):
    """The tokens trained in segment k of a run: from its start (0 or the resume's step) to its end (the end's steps,
    the kill's step, else the last training loss written)."""
    folder = Path(drive) / rid
    batch = led.get("batch_tokens") or 0
    resumes = sorted(folder.glob("config.resume*.json"))
    start = 0 if k == 0 else C.read_json(resumes[k - 1])["resume"]["step"] if k - 1 < len(resumes) else 0
    segs = led.get("segments") or []
    last_seg = k == len(segs) - 1
    end = folder / "end.json"
    if last_seg and end.exists():
        stop = C.read_json(end)["steps"]
    elif (led.get("kill") or {}).get("after_step") is not None and k == 0:
        stop = led["kill"]["after_step"]
    else:
        rows = C.read_jsonl(folder / "train_loss.jsonl")
        stop = max([r["step"] for r in rows], default=start)
    return max(0, stop - start) * batch


def record_list(drive, role, gpu=None):
    return [C.read_json(f / "record.json") for f in TC.record_folders(drive, role, gpu)]


# ----------------------------------------------------------------------------- tests

def test1(drive):
    """Each part (random, real) judged by its last record in folder order; the parts that a later record replaced are
    listed in earlier (record, part, status, passed, worst), in folder order, and not used for passed (todo1.md
    revision 4 (4): stage 1 again after attempt 1)."""
    recs = record_list(drive, "ns5gpu")
    parts, seen = {}, []
    for rec in recs:
        for name, p in (rec.get("parts") or {}).items():
            parts[name] = dict(record=rec["record_id"], status=p.get("status"), passed=p.get("passed"),
                               worst=(p.get("result") or {}).get("worst"),
                               precision=((p.get("result") or {}).get("precision")))
            if name == "real":
                dump = p.get("dump") or {}
                parts[name].update(dump=dict(run_id=dump.get("run_id"), sha256=dump.get("sha256")),
                                   gains=((p.get("result") or {}).get("gains") or {}).get("max"))
            seen.append((name, parts[name]))
    out = {name: parts.get(name, NOT_YET) for name in ("random", "real")}
    out["passed"] = all(isinstance(parts.get(n), dict) and parts[n]["passed"] is True for n in ("random", "real"))
    out["earlier"] = [dict(record=row["record"], part=name, status=row["status"], passed=row["passed"],
                           worst=row["worst"]) for name, row in seen if row is not parts[name]]
    return out


def test2(drive):
    """The latest momtest record (the part 4 request, sec. 3.5), or NOT_YET."""
    recs = record_list(drive, "momtest")
    if not recs:
        return NOT_YET
    rec = recs[-1]
    r = rec.get("result") or {}
    dump = (rec.get("inputs") or {}).get("dump") or {}
    return dict(record=rec["record_id"], status=rec.get("status"), a=r.get("a"), b=r.get("b"), c=r.get("c"),
                d=r.get("d"), e=r.get("e"), dump=dict(run_id=dump.get("run_id"), sha256=dump.get("sha256")),
                passed=rec.get("passed") is True and rec.get("status") == "complete")


def dump_link(t1, t2):
    """Test 1 real's dump against test 2's: same run_id and SHA-256, or the two pairs, marked."""
    real = t1.get("real") if isinstance(t1, dict) else None
    if not isinstance(real, dict) or not isinstance(t2, dict):
        return NOT_YET
    a, b = real.get("dump") or {}, t2.get("dump") or {}
    return dict(same=a == b and a.get("sha256") is not None, test1_real=a, test2=b)


def esttime(drive):
    """測ること 7 from the latest esttime_p8 and esttime_p32 records: status, stages' seconds, total, largest GPU
    memory; NOT_YET for a probe with no record."""
    out = {}
    for p in ESTTIME_PROBES:
        recs = record_list(drive, "esttime", p)
        if not recs:
            out[p] = NOT_YET
            continue
        rec = recs[-1]
        t = rec.get("time") or {}
        out[p] = dict(record=rec["record_id"], status=rec.get("status"), stages=t.get("stages"),
                      seconds_total=t.get("seconds_total"), gpu_memory=t.get("gpu_memory"),
                      exception_type=rec.get("exception_type"))
    return out


def rows_by_key(rows):
    out = {}
    for r in rows:
        key = (r["step"], r["subset_m"], tuple(r.get("kinds") or ()))
        out.setdefault(key, []).append(r)
    return out


def val_points(rows):
    """{(step, subset_m, kinds, version): (loss, class_sums)} of every val row's every version."""
    out = {}
    for r in rows:
        for v, x in r["versions"].items():
            if x is not None:
                out[(r["step"], r["subset_m"], tuple(r.get("kinds") or ()), v)] = (x["loss"], x["class_sums"])
    return out


def losses_of(drive, rid):
    return {r["step"]: r["train_loss"] for r in C.read_jsonl(Path(drive) / rid / "train_loss.jsonl")}


def bit_equal(a, b):
    """Same keys and the same floats bit for bit (repr of a float is exact)."""
    return set(a) == set(b) and all(json.dumps(a[k]) == json.dumps(b[k]) for k in a)


def test3(drive, runs):
    units = {t: I.unit_name("resume", 3, I.B_SMALL, 1, "a100", t) for t in ("u1", "u2", "r")}
    det_unit = I.unit_name("detprobe", 3, I.B_SMALL, 1, "a100")
    det = runs.get(det_unit, {}).get("status")
    have = {t: runs.get(u) for t, u in units.items()}
    if any(h is None or h["status"] != "complete" for h in have.values()):
        return dict(status=NOT_YET, runs={t: None if h is None else (h["run_id"], h["status"]) for t, h in have.items()},
                    passed=False)
    rid = {t: h["run_id"] for t, h in have.items()}
    vp = {t: val_points(val_rows(drive, rid[t])) for t in rid}
    tl = {t: losses_of(drive, rid[t]) for t in rid}
    ends = {t: run_files(drive, rid[t])["end"] for t in rid}
    mode = "deterministic" if det == "complete" else "normal"
    out = dict(mode=mode, detprobe=det, run_ids=rid)
    if mode == "deterministic":
        same = {}
        for a, b in (("u1", "u2"), ("u1", "r")):
            same[f"{a}_{b}"] = dict(val=bit_equal(vp[a], vp[b]), train_loss=bit_equal(tl[a], tl[b]),
                                    final_params=ends[a]["final_params_sha256"] == ends[b]["final_params_sha256"]
                                    and ends[a]["final_params_sha256"] is not None)
        out["bit_identical"] = same
        ok = all(all(v.values()) for v in same.values())
    else:
        keys = sorted(set(vp["u1"]) & set(vp["u2"]) & set(vp["r"]))
        d12 = max((abs(D(vp["u2"][k][0]) - D(vp["u1"][k][0])) for k in keys), default=None)
        d1r = max((abs(D(vp["r"][k][0]) - D(vp["u1"][k][0])) for k in keys), default=None)
        allowed = None if d12 is None else max(3 * d12, NONDET_FLOOR)
        out.update(points=len(keys), all_points=len(set(vp["u1"]) | set(vp["u2"]) | set(vp["r"])),
                   max_u2_u1=text(d12), max_r_u1=text(d1r), allowed=text(allowed))
        ok = d1r is not None and d1r <= allowed and len(keys) == len(vp["u1"]) == len(vp["r"])
    out["state"] = state_check(drive, rid["r"])
    out["passed"] = bool(ok and out["state"]["passed"])
    return out


def state_check(drive, rid):
    folder = Path(drive) / rid
    recs = sorted(folder.glob("config.resume*.json"))
    if not recs:
        return dict(passed=False, why="no config.resume<n>.json")
    res = C.read_json(recs[-1])["resume"]
    rows = [r for r in C.read_jsonl(folder / "state_index.jsonl") if r["step"] == res["step"]]
    rows += [r for p in sorted(folder.glob("state_index.jsonl.pre_resume*")) for r in C.read_jsonl(p)
             if r["step"] == res["step"]]
    copies = [r for r in mirror_rows(drive, rid) if r["file"] == "resume/state.pt" and r.get("step") == res["step"]
              and r.get("result") == "ok"]
    if not rows or not copies:
        return dict(passed=False, why=f"no state_index row or no ok copy of the state at step {res['step']}")
    row = rows[0]
    parts = res.get("state_sha256") == row.get("parts_sha256")
    whole = copies[-1]["sha256"] == row["sha256"]
    return dict(step=res["step"], parts_equal=parts, whole_equal=whole, passed=parts and whole)


def test4(drive):
    """Test 4 in both sessions' setup (the part 5 request, sec. 1.4): the latest complete setup record of each GPU kind;
    passed only when both have test 4 passed."""
    out = {}
    for gpu in I.GPU_KINDS:
        recs = [r for r in record_list(drive, "setup", gpu) if r.get("status") == "complete"]
        t4 = (recs[-1].get("test4") or {}) if recs else {}
        out[gpu] = NOT_YET if not recs else dict(record=recs[-1]["record_id"], passed=t4.get("passed"),
                                                 tests={k: v.get("passed") for k, v in t4.get("tests", {}).items()})
    out["passed"] = all(isinstance(out[g], dict) and out[g]["passed"] is True for g in I.GPU_KINDS)
    return out


def test5(drive):
    recs = [r for r in record_list(drive, "drivecheck", "l4") if "drivecheck" in (r.get("parts") or {})]
    if not recs:
        return dict(status=NOT_YET, passed=False)
    p = recs[-1]["parts"]["drivecheck"]
    return dict(record=recs[-1]["record_id"], counts=p["counts"], runs=len(p["runs"]), passed=p["passed"],
                not_match=[f for f in p["files"] if f["result"] != "match"][:20])


# ----------------------------------------------------------------------------- decisions

def gpucheck_units():
    return dict(a100_s1=I.unit_name("gpucheck", 3, I.B_BIG, 1, "a100"),
                a100_s2=I.unit_name("gpucheck", 3, I.B_BIG, 2, "a100"),
                l4_s1=I.unit_name("gpucheck", 3, I.B_BIG, 1, "l4"))


def gpucheck_rows(drive, runs):
    out = {}
    for name, unit in gpucheck_units().items():
        info = runs.get(unit)
        out[name] = val_rows(drive, info["run_id"]) if info and info["status"] == "complete" else None
    return out


ALL_THREE = ("a100_s1", "a100_s2", "l4_s1")
A100_ONLY = ("a100_s1", "a100_s2")  # todo1.md revision 3: when the L4 gpucheck was dropped


def missing_runs(rows, need):
    missing = [n for n in need if rows[n] is None]
    if not missing:
        return None
    return dict(status=NOT_YET, missing=missing, reason="these gpucheck runs have no complete record yet")


def decide1(rows):
    need = ALL_THREE
    if missing_runs(rows, need):
        return missing_runs(rows, need)
    L = {}
    for n in need:
        L[n] = {}
        for k in I.GPU_POINTS:
            x = whole_raw(rows[n], k)
            if x is None:
                return dict(status=f"{n} has no whole-val raw loss at step {k}")
            L[n][k] = D(x["loss"])
    d_seed = sum((abs(L["a100_s1"][k] - L["a100_s2"][k]) for k in I.GPU_POINTS), Decimal(0)) / len(I.GPU_POINTS)
    d_gpu = sum((abs(L["l4_s1"][k] - L["a100_s1"][k]) for k in I.GPU_POINTS), Decimal(0)) / len(I.GPU_POINTS)
    return dict(d_seed=str(d_seed), d_gpu=str(d_gpu), mix_allowed=d_gpu <= d_seed,
                losses={n: {k: str(v) for k, v in L[n].items()} for n in need},
                rule="d_GPU <= d_seed: a group (line x batch) may run on another GPU kind than the others")


def sd(xs):
    """The sample standard deviation (n - 1), in Decimal."""
    n = len(xs)
    mean = sum(xs, Decimal(0)) / n
    with localcontext() as ctx:
        ctx.prec = 40
        out = (sum(((x - mean) ** 2 for x in xs), Decimal(0)) / (n - 1)).sqrt()
    return +out  # in the default 28 digits


def decide2(rows, need=ALL_THREE):
    if missing_runs(rows, need):
        return missing_runs(rows, need)
    deltas = {8: [], 4: [], 2: []}
    for n in need:
        for k in I.GPU_POINTS:
            x = whole_raw(rows[n], k)
            if x is None:
                return dict(status=f"{n} has no whole-val raw class sums at step {k}")
            whole = part_loss(x["class_sums"], 1)
            for m in deltas:
                deltas[m].append(part_loss(x["class_sums"], m) - whole)
    sds = {m: sd(v) for m, v in deltas.items()}
    chosen = next((f"1/{m}" for m in (8, 4, 2) if sds[m] <= SD_MAX), "whole")
    return dict(runs=list(need), points=len(deltas[8]), sd_divisor=len(deltas[8]) - 1,
                sd={f"1/{m}": str(v) for m, v in sds.items()},
                mean={f"1/{m}": str(sum(v, Decimal(0)) / len(v)) for m, v in deltas.items()}, chosen=chosen,
                rule="the smallest part with sd(Delta_m) <= 0.001 (n - 1), else the whole val")


def decide3(rows, need=ALL_THREE):
    if missing_runs(rows, need):
        return missing_runs(rows, need)
    deltas = {}
    for n in need:
        a, b = (whole_raw(rows[n], s) for s in I.DELTA_STEPS)
        if a is None or b is None:
            return dict(status=f"{n} has no whole-val raw loss at steps {I.DELTA_STEPS}")
        deltas[n] = D(a["loss"]) - D(b["loss"])
    width = margin(max(deltas.values()))
    return dict(runs=list(need), deltas={n: str(v) for n, v in deltas.items()}, delta_max=str(max(deltas.values())),
                margin=str(width),
                rule="max delta <= 0.1: 0.1; else 2 max delta rounded up to a multiple of 0.05")


def margin(delta_max):
    if delta_max <= DELTA_KEEP:
        return DELTA_KEEP
    return (2 * delta_max / DELTA_STEP).to_integral_value(rounding=ROUND_CEILING) * DELTA_STEP


def decide_gpu(drive, gc):
    """決めること 1 to 3. todo1.md revision 3: when the L4 gpucheck was dropped (start --drop, read from both of its
    records), 1 is "本番はA100だけで走らせる", 2 uses the A100's 12 points (n - 1 = 11) and 3 the A100's two deltas;
    otherwise all three runs (18 points, 17). Records that disagree on the drop decide nothing."""
    log, sess = drop_records(drive)
    name = "gpucheck_l4"
    if (name in log) != (name in sess):
        why = dict(status=NOT_YET, reason=f"the drop records disagree on {name}: drops.jsonl "
                                          f"{'has' if name in log else 'lacks'} it, the sessions "
                                          f"{'have' if name in sess else 'lack'} it")
        return dict(d1=why, d2=why, d3=why)
    if name in log:
        return dict(d1=dict(status="gpucheck_l4 dropped", mix_allowed=False,
                            rule="todo1.md 費用と上限: when the L4 gpucheck is dropped, the main runs use A100 only"),
                    d2=decide2(gc, A100_ONLY), d3=decide3(gc, A100_ONLY))
    return dict(d1=decide1(gc), d2=decide2(gc), d3=decide3(gc))


def decide4(drive, runs):
    out, bad = {}, []
    for unit, info in sorted(runs.items()):
        for a in info["attempts"]:
            losses = {k: v for k, v in losses_of(drive, a["run_id"]).items() if I.finite(v)}
            batch = I.run_batch(drive, a["run_id"])
            v = I.warmup_violation(losses, batch)
            if v is not None:
                bad.append(dict(run_id=a["run_id"], step=v[0], average=str(v[1]), least_before=str(v[2]),
                                batch_tokens=batch, window_steps=I.warmup_window(batch)[0]))
            out[a["run_id"]] = None if v is None else v[0]
    return dict(runs=len(out), violations=bad, passed=not bad,
                rule="revision 5: the mean of the training loss over 2,621,440 tokens (2,621,440 / B steps), up to "
                     "26,214,400 tokens (step 26,214,400 / B), never 0.1 or more above its least before")


def decide5(drive):
    out = {}
    for gpu in I.GPU_KINDS:
        recs = [r for r in record_list(drive, "setup", gpu) if r.get("status") == "complete"]
        out[gpu] = NOT_YET if not recs else dict(train_tokens=recs[-1]["train_tokens"],
                                                 ok=recs[-1]["train_tokens_ok"],
                                                 reserved=[r["name"] for r in recs[-1]["reserved"]["reserved"]])
    return dict(by_gpu=out, minimum=TC.MIN_TRAIN_TOKENS, passed=any(isinstance(v, dict) and v["ok"] for v in
                                                                      out.values()))


# ----------------------------------------------------------------------------- the whole summary


def drop_records(drive):
    """The names start --drop recorded: in drops.jsonl (todo1's record) and in the sessions' records."""
    log = {d["name"] for d in C.read_jsonl(Path(drive) / "drops.jsonl")}
    sess = {d["name"] for s in TC.sessions(drive) for d in s.get("drops") or []}
    return log, sess


def planned_units(drive):
    dropped = {I.drop_unit(d["name"]) for d in C.read_jsonl(Path(drive) / "drops.jsonl")}
    out = []
    for item in I.ITEMS:
        if item == "resume2":
            continue
        for unit in I.item_units(item):
            if unit not in dropped and unit not in out:
                out.append(unit)
    return out, sorted(dropped)


def mbfit_units():
    return {m: I.unit_name("mbfit", 3, I.B_BIG, 1, "l4", f"m{m}") for m in I.MBFIT_SIZES}


def oom_phase(drive, rid):
    return (TC.read_ledger(drive, rid) or {}).get("mbfit_oom_phase")


def planned_check(drive, runs, planned):
    """合格基準 1's runs (the part 5 request, sec. 1.1): dict(missing {unit: why}, met_with_reason {unit: reason},
    not_needed [units], m_star). mbfit: m* is the first of 64, 32, 16 whose last attempt is complete; a larger size is
    met with its reason when its last attempt is an oom in training, and missing otherwise; a smaller one is not
    needed; with no m* none is met. Criterion 1 holds on mbfit exactly when mbfit_from finds its size. detprobe's
    exception is met with its reason. r's killed_for_test3 counts as before."""
    sizes = {u: m for m, u in mbfit_units().items()}
    status = {u: runs[u]["status"] if u in runs else None for u in planned}
    m_star = next((m for m in I.MBFIT_SIZES if status.get(mbfit_units()[m]) == "complete"), None)
    det = I.unit_name("detprobe", 3, I.B_SMALL, 1, "a100")
    missing, reasons, not_needed = {}, {}, []
    for u in planned:
        if u in sizes:
            m, st = sizes[u], status[u]
            phase = oom_phase(drive, runs[u]["run_id"]) if st == "oom" else None
            what = NOT_YET if st is None else MBFIT_OOM_REASON if phase == "train" else st + (
                f"（mbfit_oom_phase {phase}）" if st == "oom" else "")
            if m_star is None:
                missing[u] = f"{what}。入った大きさがない（m*がない）"
            elif m > m_star and what == MBFIT_OOM_REASON:
                reasons[u] = MBFIT_OOM_REASON
            elif m > m_star:
                missing[u] = what
            elif m < m_star:
                not_needed.append(u)
            continue
        status_u = status[u]
        if u == det and status_u == "exception":
            reasons[u] = DETPROBE_REASON
        elif status_u == "complete" or (u.endswith("_r") and status_u == I.KILLED):
            continue
        else:
            missing[u] = NOT_YET if status_u is None else status_u
    return dict(missing=missing, met_with_reason=reasons, not_needed=not_needed, m_star=m_star)


def session_kinds(drive):
    """{session_id: [GPU kinds]} from the setup records of each session (their probe's GPU kind, else the record's)."""
    out = {}
    for gpu in I.GPU_KINDS:
        for rec in record_list(drive, "setup", gpu):
            kind = (rec.get("probe") or {}).get("gpu_kind") or rec.get("gpu")
            if rec.get("session_id") and kind in I.GPU_KINDS:
                out.setdefault(rec["session_id"], set()).add(kind)
    return {sid: sorted(k) for sid, k in out.items()}


def measure6(drive):
    """測ること 6 (the part 5 request, sec. 1.2): every session closed with a start and an end reading of the units, and
    a session of the A100 and one of the L4, known by the setup records; a session with no setup record needs no kind
    (the answer of 2026-12-23)."""
    kinds, problems = session_kinds(drive), []
    sessions = TC.sessions(drive)
    for s in sessions:
        sid, readings = s["session_id"], {r.get("kind") for r in s.get("readings", [])}
        if not s.get("closed"):
            problems.append(f"セッション {sid} が閉じていない")
        problems += [f"セッション {sid} に{name}の読みがない" for kind, name in (("start", "初め"), ("end", "終わり"))
                     if kind not in readings]
    for gpu in I.GPU_KINDS:
        if not any(gpu in kinds.get(s["session_id"], ()) for s in sessions):
            problems.append(f"{gpu}のセッションがない")
    return dict(passed=not problems, problems=problems, kinds={s["session_id"]: kinds.get(s["session_id"], [])
                                                               for s in sessions})


def measure8(drive):
    """測ること 8: a complete setup record of the A100 and of the L4, each with the 21 files' token counts."""
    problems = []
    for gpu in I.GPU_KINDS:
        recs = [r for r in record_list(drive, "setup", gpu) if r.get("status") == "complete"]
        if not recs:
            problems.append(f"{gpu}: completeのsetupがない")
            continue
        tokens = recs[-1].get("tokens") or {}
        if sorted(tokens) != sorted(TC.DATA_FILES) or not all(
                isinstance(v, int) and not isinstance(v, bool) for v in tokens.values()):
            problems.append(f"{gpu}: {recs[-1]['record_id']} に21個のtoken数がない")
    return dict(passed=not problems, problems=problems)


def measure9(usage):
    """測ること 9: the three drive --when records the notebook makes, in the drivecheck records' drive_usage."""
    have = {u.get("when") for u in usage}
    missing = [w for w in DRIVE_WHENS if w not in have]
    return dict(passed=not missing, missing=missing)


def criterion1(check, est_missing, m6, m8, m9):
    not_yet = []
    if not m6["passed"]:
        not_yet.append("測ること6 (" + "; ".join(m6["problems"]) + ")")
    if est_missing:
        not_yet.append("測ること7 (" + ", ".join(est_missing) + ")")
    if not m8["passed"]:
        not_yet.append("測ること8 (" + "; ".join(m8["problems"]) + ")")
    if not m9["passed"]:
        not_yet.append("測ること9 (" + ", ".join(f"drive --when {w}" for w in m9["missing"]) + ")")
    return dict(passed=not check["missing"] and not not_yet, missing_runs=list(check["missing"]),
                why=check["missing"], met_with_reason=check["met_with_reason"], not_needed=check["not_needed"],
                not_yet=not_yet)


def stray_runs(drive, runs):
    """合格基準 3 (the part 5 request, sec. 1.3): todo1_run.ask_problems' rule on the last attempts."""
    out = []
    for unit, info in runs.items():
        status = info["status"]
        if status not in I.ASK_STATUSES:
            continue
        phase = oom_phase(drive, info["run_id"]) if I.role_of(unit) == "mbfit" and status == "oom" else None
        if phase == "train" or (I.role_of(unit) == "detprobe" and status == "exception"):
            continue
        out.append(dict(run_id=info["run_id"], status=status, **(
            dict(mbfit_oom_phase=phase) if I.role_of(unit) == "mbfit" and status == "oom" else {})))
    return out


def summarize(drive):
    drive = Path(drive)
    runs = last_attempts(drive)
    planned, dropped = planned_units(drive)
    per_run = {}
    for unit, info in sorted(runs.items()):
        rid = info["run_id"]
        files = run_files(drive, rid)
        led = files["ledger"]
        rows = val_rows(drive, rid)
        end = files["end"] or {}
        # 測ること 2 on a process's first run only: a later run's time since the process start holds the runs before
        index = (((led or {}).get("segments") or [{}])[-1] or {}).get("index")
        since = end.get("first_step_since_process_start_s")
        per_run[rid] = dict(
            unit=unit, status=info["status"], attempts=info["attempts"], gpu=(led or {}).get("gpu_model"),
            step_time=step_times(drive, unit, rid, led) if info["status"] == "complete" else None,
            first_step_s=end.get("first_step_s"), process_index=index,
            compile_s=since if index == 0 else None, since_process_start_s=since, compiles=end.get("compiles"),
            val_time=val_times(rows) if I.role_of(rid) == "gpucheck" else None,
            checkpoints=ckpt_measures(drive, rid) if I.role_of(rid) in ("gpucheck", "resume") else None,
            memory=gpu_memory(drive, rid, files), train_time_s=end.get("train_time_s"), steps=end.get("steps"),
            tokens=end.get("tokens"), wandb_status=(led or {}).get("wandb_status"),
            settings_sha256_matches=(led or {}).get("settings_sha256_matches"))
    mb, why = mbfit_from(runs, drive)
    sessions = session_measures(drive, runs)
    used = TC.used_so_far(TC.sessions(drive))
    setups = {gpu: [dict(record=r["record_id"], status=r["status"], tokens=r.get("tokens"),
                         train_tokens=r.get("train_tokens"), probe={k: (r.get("probe") or {}).get(k) for k in
                                                                    VERSION_KEYS})
                    for r in record_list(drive, "setup", gpu)] for gpu in I.GPU_KINDS}
    usage = [dict(record=r["record_id"], **u) for gpu in I.GPU_KINDS for r in record_list(drive, "drivecheck", gpu)
             for u in r.get("drive_usage", [])]
    gc = gpucheck_rows(drive, runs)
    tests = dict(test1=test1(drive), test2=test2(drive), test3=test3(drive, runs), test4=test4(drive),
                 test5=test5(drive))
    link = dump_link(tests["test1"], tests["test2"])
    est = esttime(drive)
    est_missing = [f"esttime_{p}" for p in ESTTIME_PROBES if not (isinstance(est[p], dict) and est[p]["status"] ==
                                                                   "complete")]
    decisions = dict(decide_gpu(drive, gc), d4=decide4(drive, runs), d5=decide5(drive))
    measures = dict(m6=measure6(drive), m8=measure8(drive), m9=measure9(usage))
    stray = stray_runs(drive, runs)
    wandb_missing = [rid for rid, r in per_run.items() if r["wandb_status"] != "ok"]
    criteria = {
        "1 測ること1〜9": criterion1(planned_check(drive, runs, planned), est_missing, measures["m6"], measures["m8"],
                                 measures["m9"]),
        "2 テスト1〜5": dict(passed=all(isinstance(t, dict) and t.get("passed") for t in tests.values())),
        "3 oom・nonfinite・exception・tool_errorなし": dict(passed=not stray, runs=stray),
        "4 warmupの確かめ": dict(passed=decisions["d4"]["passed"]),
        "5 ユニット30以下": dict(passed=used <= I.UNITS_CAP, used=str(used)),
        "6 DriveとW&B・checksum": dict(passed=tests["test5"].get("passed") is True and not wandb_missing,
                                       wandb_missing=wandb_missing),
    }
    return dict(made_at=C.iso(), drive=str(drive), commit=safe_commit(), planned_units=planned, dropped=dropped,
                runs=per_run, mbfit=dict(microbatch=mb, why=why), sessions=sessions, units_used=str(used),
                setup=setups, data_tokens=decide5(drive), drive_usage=usage, measures_6_8_9=measures,
                esttime=est, dump_link=link, tests=tests, decisions=decisions, criteria=criteria,
                stage1_done=all(c["passed"] for c in criteria.values()))


VERSION_KEYS = ("gpu_name", "gpu_memory_total_mib", "gpu_driver", "smi_cuda_version", "python", "torch", "cuda",
                "cudnn", "triton", "numpy", "wandb", "float32_matmul_precision", "cuda_matmul_allow_tf32",
                "mem_total_kib", "pip_freeze_sha256")


def safe_commit():
    try:
        return TC.commit()
    except C.ToolError:
        return None


def mbfit_from(runs, drive):
    st = {u: (v["status"], v["attempt"], v["run_id"]) for u, v in runs.items()}
    for m in I.MBFIT_SIZES:
        unit = I.unit_name("mbfit", 3, I.B_BIG, 1, "l4", f"m{m}")
        s = st.get(unit)
        if s is None:
            return None, NOT_YET if m == I.MBFIT_SIZES[0] else f"m{m} has not run"
        if s[0] == "complete":
            return m, f"m{m} complete"
        led = TC.read_ledger(drive, s[2]) or {}
        if s[0] == "oom" and led.get("mbfit_oom_phase") == "train":
            continue
        return None, f"m{m} ended {s[0]}"
    return None, "none of 64, 32 and 16 fits"


# ----------------------------------------------------------------------------- output

def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def markdown(res):
    L = [f"# exp07 TODO1 まとめ ({res['made_at']})", "", f"- Drive: `{res['drive']}`; commit `{res['commit']}`",
         f"- 段1のユニット: {res['units_used']} (上限 {I.UNITS_CAP})",
         f"- 外した項目: {', '.join(res['dropped']) or 'なし'}", f"- mbfit: {fmt(res['mbfit']['microbatch'])} "
         f"({res['mbfit']['why']})", "", "## runごと（測ること1〜5）", "",
         "| run_id | 終わり方 | 1 stepの中央値 s | MuonH s | AdamW s | compile s | compiles | 最大allocated MiB | "
         "nvidia-smi最大 MiB |",
         "|---|---|---|---|---|---|---|---|---|"]
    for rid, r in res["runs"].items():
        st = r["step_time"] or {}
        mem = r["memory"] or {}
        alloc = mem.get("max_memory_allocated")
        L.append(f"| `{rid}` | {r['status']} | {fmt(st.get('step_s'))} | {fmt(st.get('muonh_s'))} | "
                 f"{fmt(st.get('adamw_s'))} | {fmt(r['compile_s'])} | {fmt(r['compiles'])} | "
                 f"{fmt(None if alloc is None else alloc / 2**20)} | {fmt(mem.get('nvidia_smi_max_used_mib'))} |")
    L += ["", "1 stepの時間は run ごとに step 1〜11 を除く。画面の行の差（gpucheck）は、学習のlossを書くstep "
          f"（{TRAIN_LOG_EVERY}の倍数）も除く。",
          "compile s（測ること2）は process の最初のrunだけに出す（2本目以降は前のrunの時間を含むので「-」。元の値は"
          "JSONの since_process_start_s）。", "",
          "### 画面の行の差と、valの行の train_time_s（同期）の比べ（判定には使わない）", ""]
    for rid, r in res["runs"].items():
        sc = (r["step_time"] or {}).get("sync_check")
        if sc:
            L.append(f"- `{rid}`: " + json.dumps(sc, ensure_ascii=False)
                     + (" **1%を超える**" if sc.get("over_1pct") else ""))
    L += ["", "## valの時間（測ること3、gpucheckの最後のstep）", ""]
    for rid, r in res["runs"].items():
        if r["val_time"]:
            parts = ", ".join(f"{k} {fmt(v['seconds'])} s" for k, v in sorted(r["val_time"]["parts"].items()))
            L.append(f"- `{rid}` step {r['val_time']['step']}: {parts}")
    L += ["", "## 保存点（測ること4）", ""]
    for rid, r in res["runs"].items():
        c = r["checkpoints"]
        if c:
            L.append(f"- `{rid}`: 解析用 {fmt(c['ckpt']['local_bytes']['median'])} bytes, 書き込み "
                     f"{fmt(c['ckpt']['local_seconds']['median'])} s, Drive {fmt(c['ckpt']['drive_seconds']['median'])}"
                     f" s ({c['ckpt']['copies_ok']}/{c['ckpt']['copies']} ok); 再開用 "
                     f"{fmt(c['state']['local_bytes']['median'])} bytes, 書き込み "
                     f"{fmt(c['state']['local_seconds']['median'])} s, SHA {fmt(c['state']['sha256_seconds']['median'])}"
                     f" s, Drive {fmt(c['state']['drive_seconds']['median'])} s ({c['state']['copies_ok']}/"
                     f"{c['state']['copies']} ok)")
    L += ["", "## セッション（測ること6）", ""]
    for s in res["sessions"]:
        L.append(f"- {s['session_id']}: ユニット {s['units_used']}, 接続 {fmt(s['connected_s'])} s, 学習token "
                 f"{s['tokens_trained']}, 閉じた {s['closed']}")
    L += ["", "## 推定1回の時間（測ること7、esttime。どちらにするかはユーザーが時間とユニットで決める）", ""]
    for p, e in res["esttime"].items():
        if isinstance(e, str):
            L.append(f"- {p}: {e}")
            continue
        mem = e["gpu_memory"] or {}
        alloc = mem.get("max_allocated")
        L.append(f"- {p}: {e['status']}, 合計 {fmt(e['seconds_total'])} s, 最大allocated "
                 f"{fmt(None if alloc is None else alloc / 2**20)} MiB; 段階 " + json.dumps(
                     {k: round(v, 3) for k, v in (e["stages"] or {}).items()}, ensure_ascii=False)
                 + (f"; 例外 {e['exception_type']}" if e["exception_type"] else ""))
    link = res["dump_link"]
    L += ["", "- テスト1の実際の入力とテスト2のdump: " + (link if isinstance(link, str) else (
        "同じ " if link["same"] else "**違う** ") + json.dumps({k: v for k, v in link.items() if k != "same"},
                                                              ensure_ascii=False)),
          f"- 測ること8（token数）: {json.dumps(res['data_tokens'], ensure_ascii=False)}", "",
          "## Driveの使用量（測ること9）", ""]
    for u in res["drive_usage"]:
        q = u["storage_quota"]
        L.append(f"- {u['when']} ({u['at']}): usage {q.get('usage')}, inDrive {q.get('usageInDrive')}, trash "
                 f"{q.get('usageInDriveTrash')}; ゴミ箱のstate.pt・*.tmp {u['trashed']['count']}個 "
                 f"{u['trashed']['bytes']} bytes")
    L += ["", "## テスト", ""]
    for k, t in res["tests"].items():
        if k == "test1":
            L += test1_lines(t)
            continue
        L.append(f"- {k}: " + (t if isinstance(t, str) else json.dumps(t, ensure_ascii=False)))
    L += ["", "## 決めること（規則で決まる）", ""]
    for k, d in res["decisions"].items():
        L.append(f"- {k}: " + json.dumps(d, ensure_ascii=False))
    L += ["", "## 合格基準", ""]
    for k, c in res["criteria"].items():
        if k.startswith("1 "):
            L += criterion1_lines(k, c)
            continue
        L.append(f"- {k}: {'満たした' if c['passed'] else '満たしていない'} " + json.dumps(
            {a: b for a, b in c.items() if a != 'passed'}, ensure_ascii=False))
    L.append(f"- 段1を終えた: {res['stage1_done']}")
    return "\n".join(L) + "\n"


def test1_lines(t):
    """テスト1 judged by each part's last record, then the records of earlier attempts that later ones replaced
    (todo1.md revision 4 (4)), listed and not judged."""
    L = ["- test1: " + json.dumps({k: v for k, v in t.items() if k != "earlier"}, ensure_ascii=False)]
    if not t["earlier"]:
        L.append("  - 前の試行: なし")
    for e in t["earlier"]:
        L.append(f"  - 前の試行（合否には使わない）: `{e['record']}` {e['part']}: status {e['status']}, passed "
                 f"{e['passed']}, worst " + json.dumps(e["worst"], ensure_ascii=False))
    return L


def criterion1_lines(name, c):
    """合格基準 1 with the runs met by their reason, the sizes not needed and what is missing, by name."""
    L = [f"- {name}: {'満たした' if c['passed'] else '満たしていない'}"]
    for unit, reason in c["met_with_reason"].items():
        L.append(f"  - 理由を記録して満たした: `{unit}`（{reason}）")
    for unit in c["not_needed"]:
        L.append(f"  - 要らない（入った大きさより小さい）: `{unit}`")
    for unit, why in c["why"].items():
        L.append(f"  - 足りないrun: `{unit}`（{why}）")
    for line in c["not_yet"]:
        L.append(f"  - まだない: {line}")
    return L


def write_outputs(drive, res):
    folder = Path(drive) / "check"
    stamp = C.compact()
    base = folder / f"todo1_{stamp}"
    k = 1
    while base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        k += 1
        base = folder / f"todo1_{stamp}_{k}"
    TC.drive_write(base.with_suffix(".json"), C.json_text(res), create=True)
    TC.drive_write(base.with_suffix(".md"), markdown(res), create=True)
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else TC.default_drive()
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
