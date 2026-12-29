"""exp07 TODO6 (Figure C): the runs' specs, their order and trials, the runs' summary for todo6_analysis and the GPU
work time (todo/todo6.md "固定する条件", "止める条件" and the approval's items 2 and 12; design v3.1 sec. 4.1 and 5.1;
the part 19a request of 2026-12-27, sec. 4). No GPU is used and nothing here prints.

fixed_values(root): the stage 2 and 3 values every Figure C run takes (todo4_items.production_values on the files of
todo4_items.INPUT_FILES, each checked against its SHA-256).
run_spec(gate, inp, fixed, ...): one run's spec (todo6_train's format exp07-todo6-run-1), gate being the gate folder,
checked as todo6_analysis.check_gate checks it.
run_order(gate) and next_action(gate, attempts): the order l3_adapt_s1, l3_ramp_s1, l3_adapt_s2, ... and what to do
next from the trials so far. A trial is a dict: attempt (from 1), status (TRIAL_STATUSES), released (a bool, for an
ask trial once the chat has answered), and, for a finished trial of seed 1, val_rows (its val.jsonl rows),
stop_versions and target_loss (its spec's), from which seed 2 on take the selected version.
runs_summary(...): the summary (format exp07-todo6-runs-1) of the counted trials' run folders; a trial counted there
also has run_id.
gpu_work_seconds(process_logs): the union of the processes' intervals (roles train, estimate and gputest).
"""
import datetime
import importlib.util
import json
import math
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


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
I4 = _load("todo4_items", "exp07_todo4_items")
FA = _load("todo5_figa", "exp07_todo5_figa")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
R5.SHA_CACHE_ON = False
IN = _load("todo6_inputs", "exp07_todo6_inputs")
RU = _load("todo6_rules", "exp07_todo6_rules")
AN = _load("todo6_analysis", "exp07_todo6_analysis")
TR = _load("todo6_train", "exp07_todo6_train")

StopAndAsk = IN.StopAndAsk
FIXED_FILES = ("stage2_summary", "stage3_summary", "target", "common_tokens")
FIXED_KEYS = ("aux_mult", "ewa_taus", "radius", "versions", "target_loss", "mode")
GPU_KINDS = ("a100", "h100")
TRIAL_STATUSES = ("reached", "unreached", "diverged", "estimate_failed", "interrupted", "resume_refused",
                  "stopped_at_cap", "ask")
FINISHED = ("reached", "unreached", "diverged", "estimate_failed", "stopped_at_cap")  # a run that is over
END_OF = dict(reached=("complete", "target_reached"), unreached=("complete", "token_cap"),
              diverged=("nonfinite", None), estimate_failed=("estimate_failed", None))
WORK_ROLES = ("train", "estimate", "gputest")


# ----------------------------------------------------------------------------- sec. 4.1: the specs

def fixed_values(root):
    """The stage 2 and 3 values of every Figure C run: todo4_items.production_values on the four files of
    todo4_items.INPUT_FILES under root (MyDrive/optim-cbs/exp07), each checked against the table's SHA-256. Stops
    (StopAndAsk) for a file of another SHA-256, a value production_values refuses and a mode that is not normal."""
    root = Path(root)
    docs = {}
    for name in FIXED_FILES:
        f = I4.INPUT_FILES[name]
        path = root / f["path"]
        if not path.is_file() or C.sha256_file(path) != f["sha256"]:
            raise StopAndAsk(f"{f['path']} is not there with the SHA-256 of todo4_items.INPUT_FILES")
        docs[name] = json.loads(path.read_text())
    try:
        v = I4.production_values(docs["stage2_summary"], docs["stage3_summary"], docs["target"],
                                 docs["common_tokens"])
    except ValueError:
        raise StopAndAsk("todo4_items.production_values refused the stage 2 and 3 files") from None
    if v["mode"] != "normal":
        raise StopAndAsk("stage 2's mode is not normal")
    return {k: v[k] for k in FIXED_KEYS}


def run_name(arm, seed):
    return f"l3_{arm}_s{seed}"


def run_spec(gate, inp, fixed, *, arm, seed, attempt, gpu_kind, selected_version, data_dir, reserved_files, probe):
    """One run's spec (sec. 4.1). gate: the gate folder (gate.json and manifest.json), checked as
    todo6_analysis.check_gate checks it against inp (todo6_inputs.read_inputs(root)): a gate whose action is
    do_not_run stops. probe: probe_seqs, reserved_dir and reserved_json (probe_mbs is todo5_run.PROBE_MBS)."""
    g = AN.check_gate(gate, inp)
    if arm not in ("adapt", "ramp"):
        raise StopAndAsk("arm is not adapt or ramp (the fixed arm is the GPU tests' only)")
    if g["action"] != "run_both" and arm == "ramp":
        raise StopAndAsk("gate.json's action does not run the ramp")
    if not (IN.is_int(seed) and 1 <= seed <= g["n"] + 1 and IN.is_int(attempt) and attempt >= 1):
        raise StopAndAsk("seed is not 1 to n + 1 or attempt is not >= 1")
    if gpu_kind not in GPU_KINDS:
        raise StopAndAsk("gpu_kind is not a100 or h100")
    if inp["L_star"] != fixed["target_loss"]:
        raise StopAndAsk("todo5's L* is not stage 3's target_loss")
    if seed == 1:
        stop_versions = list(fixed["versions"])
    else:
        if selected_version not in fixed["versions"]:
            raise StopAndAsk("the selected version is not one of the versions")
        stop_versions = [selected_version]
    if not (isinstance(probe, dict) and sorted(probe) == ["probe_seqs", "reserved_dir", "reserved_json"]):
        raise StopAndAsk("probe is not {probe_seqs, reserved_dir, reserved_json}")
    polar, mu = I4.LINES[3]
    name = run_name(arm, seed)
    spec = dict(
        format=TR.SPEC_FORMAT, run_id=f"exp07-todo6-{name}_{gpu_kind}_a{attempt}", name=name, arm=arm, seed=seed,
        attempt=attempt, B0=RU.B0, batch_step=RU.STEP_BATCH, B_cap=g["B_cap"], token_cap=RU.TOKEN_CAP,
        lr_fit=dict(alpha=g["lr_fit"]["alpha"], gamma=g["lr_fit"]["gamma"]), aux_mult=fixed["aux_mult"],
        c3=g["scales"]["c3"] if arm == "adapt" else None, c_r=g["scales"]["c_r"] if arm == "ramp" else None,
        mu=mu, polar=polar, microbatch_seqs=I4.MBS, data_dir=str(data_dir), reserved_files=str(reserved_files),
        ewa_taus=list(fixed["ewa_taus"]), ewa_radius=[fixed["radius"]], warmup_steps=I4.WARMUP_STEPS,
        val_subset_m=I4.VAL_SUBSET_M, val_microbatch_seqs=I4.VAL_MBS, target_loss=inp["L_star"],
        fine_margin=I4.FINE_MARGIN, stop_versions=stop_versions,
        probe=dict(probe, probe_mbs=R5.PROBE_MBS), test=None)
    try:
        TR.validate_spec(spec)
    except TR.SpecError as e:
        raise StopAndAsk(f"the spec built is not valid: {e}") from None
    return spec


# ----------------------------------------------------------------------------- sec. 4.2: the order and the trials

def run_order(gate):
    """Seed 1 to n + 1: l3_adapt_s<seed>, then (action run_both) l3_ramp_s<seed>."""
    out = []
    for s in range(1, gate["n"] + 2):
        out.append(run_name("adapt", s))
        if gate["action"] == "run_both":
            out.append(run_name("ramp", s))
    return out


def _check_trials(order, attempts):
    for name, trials in attempts.items():
        if name not in order:
            raise StopAndAsk(f"{name} is not a run of gate.json's action and n")
        if not isinstance(trials, list):
            raise StopAndAsk(f"{name}: the trials are not a list")
        for i, t in enumerate(trials, start=1):
            if not (isinstance(t, dict) and t.get("attempt") == i and t.get("status") in TRIAL_STATUSES):
                raise StopAndAsk(f"{name}: a trial's attempt or status is not one of the rules'")
            if i < len(trials) and t["status"] in FINISHED + ("interrupted",):
                raise StopAndAsk(f"{name}: a trial follows a finished or interrupted one")


def excluded_runs(order, attempts):
    """The runs the rules leave out (design sec. 4.1, todo6_analysis.NOT_RUN_AFTER): after the adaptive seed 1 ends
    unreached, diverged or estimate_failed, every other run; after the ramp's seed 1 does, the ramp's later seeds."""
    def last(name):
        tr = attempts.get(name) or []
        return tr[-1]["status"] if tr else None
    out = set()
    if last(run_name("adapt", 1)) in AN.NOT_RUN_AFTER:
        out |= {n for n in order if n != run_name("adapt", 1)}
    if last(run_name("ramp", 1)) in AN.NOT_RUN_AFTER:
        out |= {n for n in order if n.startswith("l3_ramp_") and n != run_name("ramp", 1)}
    return out


def selected_version(trial):
    """The arm's seed-1 version: todo5_figa.best_S over its val rows (extra left out), its target and stop versions."""
    rows = [r for r in trial.get("val_rows") or [] if "extra" not in r["kinds"]]
    S, version = FA.best_S(rows, trial["target_loss"], trial["stop_versions"])
    if version is None or not math.isfinite(S):
        raise StopAndAsk("the arm's seed 1 has no version below the target")
    return version


def next_action(gate, attempts):
    """What to do next (sec. 4.2): dict(action=start|resume|ask|done, name, attempt, selected_version, reason). The
    first run of the order that is not over decides; the time cap and the Drive's use are not looked at here."""
    order = run_order(gate)
    _check_trials(order, attempts)
    skip = excluded_runs(order, attempts)
    for name in skip:
        if attempts.get(name):
            raise StopAndAsk(f"{name} has trials although the rules leave it out")

    def start(name, attempt):
        arm, seed = name.split("_")[1], int(name.split("_s")[-1])
        sel = None
        if seed > 1:
            trials = attempts.get(run_name(arm, 1)) or []
            if not trials or trials[-1]["status"] != "reached":
                raise StopAndAsk(f"{name}: the arm's seed 1 has not reached the target")
            sel = selected_version(trials[-1])
        return dict(action="start", name=name, attempt=attempt, selected_version=sel, reason=None)
    for name in order:
        if name in skip:
            continue
        trials = attempts.get(name) or []
        if not trials:
            return start(name, 1)
        t = trials[-1]
        st = t["status"]
        if st == "stopped_at_cap":
            return dict(action="done", name=None, attempt=None, selected_version=None, reason="stopped_at_cap")
        if st in FINISHED:
            continue
        if st == "interrupted":
            return dict(action="resume", name=name, attempt=t["attempt"], selected_version=None, reason=None)
        if st == "resume_refused":
            return start(name, t["attempt"] + 1)
        if t.get("released") is True:  # ask, answered: from the start with the next number
            return start(name, t["attempt"] + 1)
        return dict(action="ask", name=name, attempt=t["attempt"], selected_version=None, reason="ask")
    return dict(action="done", name=None, attempt=None, selected_version=None, reason="all runs are over")


# ----------------------------------------------------------------------------- sec. 4.3: the runs' summary

def batches_of(loss_rows):
    """The (from_step, to_step, batch) intervals of train_loss.jsonl's rows, whose steps must be 1, 2, 3, ..."""
    out = []
    for i, r in enumerate(sorted(loss_rows, key=lambda r: r["step"]), start=1):
        if r["step"] != i:
            raise StopAndAsk("train_loss.jsonl's steps are not 1, 2, 3, ...")
        TR.intervals_add(out, r["step"], r["batch"])
    return out


def missing_row(name, status, spec_json):
    """The part 19c request's sec. 2.2 (the user's decision 記録なしとして扱う): a trial stopped at the cap before its
    training wrote config.json keeps its row, with its settings from the first process's spec.json and nothing
    measured. todo6_analysis takes a stopped_at_cap row out of every judgement (run_shape, arm_values)."""
    if status != "stopped_at_cap" or spec_json is None:
        raise StopAndAsk(f"{name}: config.json is missing and the trial is not one stopped at the cap with no record")
    try:
        spec = json.loads(Path(spec_json).read_text())
    except (OSError, ValueError) as e:
        raise StopAndAsk(f"{name}: stopped at the cap with no record, and its spec.json cannot be read "
                         f"({type(e).__name__})") from None
    if not isinstance(spec, dict) or sorted(spec) != sorted(TR.SPEC_KEYS):
        raise StopAndAsk(f"{name}: spec.json does not have the keys of config.json's spec")
    if spec["name"] != name or spec["test"] is not None:
        raise StopAndAsk(f"{name}: spec.json's spec is not this run's or is a test's")
    seed = spec["seed"]
    config = {k: spec[k] for k in AN.CONFIG_KEYS}
    config["ewa_taus"] = [float(t) for t in config["ewa_taus"]]  # as todo6_train.validate_spec puts it in config.json
    return dict(name=name, arm=spec["arm"], seed=seed, status=status, config=config,
                selected_version=None if seed == 1 else spec["stop_versions"][0], val_rows=[], batches=[],
                decisions=[], train_time_s=0.0, estimate_seconds_total=0.0, record_missing=True)


def summary_row(run_dir, name, status, spec_json=None):
    rd = Path(run_dir)
    if not (rd / "config.json").is_file():
        return missing_row(name, status, spec_json)
    cfg = json.loads((rd / "config.json").read_text())
    spec = cfg["spec"]
    if spec["name"] != name or spec["test"] is not None:
        raise StopAndAsk(f"{name}: config.json's spec is not this run's or is a test's")
    end = json.loads((rd / "end.json").read_text()) if (rd / "end.json").is_file() else None
    if status in END_OF:
        if end is None or (end["status"], end["stop_reason"] if end["status"] == "complete" else None) != \
                END_OF[status]:
            raise StopAndAsk(f"{name}: end.json is not that of a {status} trial")
    val_rows = [dict(step=r["step"], tokens=r["tokens"], kinds=r["kinds"], versions=r["versions"])
                for r in T.read_jsonl(rd / "val.jsonl") if "extra" not in r["kinds"]]
    decs = T.read_jsonl(rd / "decisions.jsonl")
    if end is not None:
        train_s, est_s = end["train_time_s"], end["estimate_seconds_total"]
    else:  # stopped at the cap with no end.json: the last val row's time and the decisions' estimate seconds
        vals = T.read_jsonl(rd / "val.jsonl")
        train_s = float(vals[-1]["train_time_s"]) if vals else 0.0
        est_s = math.fsum(d["estimate_seconds"] for d in decs)
    seed = spec["seed"]
    return dict(name=name, arm=spec["arm"], seed=seed, status=status,
                config={k: spec[k] for k in AN.CONFIG_KEYS},
                selected_version=None if seed == 1 else spec["stop_versions"][0], val_rows=val_rows,
                batches=batches_of(T.read_jsonl(rd / "train_loss.jsonl")),
                decisions=[{k: d[k] for k in AN.DECISION_KEYS} for d in decs], train_time_s=float(train_s),
                estimate_seconds_total=float(est_s))


def runs_summary(root_runs, attempts, gate, gpu_kind, gpu_names, stopped_at_cap):
    """The summary of every run's counted trial (its last, of a FINISHED status) from <root_runs>/<run_id>/, checked
    by todo6_analysis.check_runs and run_shape before it is returned."""
    order = run_order(gate)
    _check_trials(order, attempts)
    rows = []
    for name in order:
        trials = attempts.get(name) or []
        if not trials or trials[-1]["status"] not in FINISHED:
            continue
        t = trials[-1]
        rows.append(summary_row(Path(root_runs) / t["run_id"], name, t["status"], t.get("spec_json")))
    doc = dict(format=AN.RUNS_FORMAT, gpu_kind=gpu_kind, gpu_names=list(gpu_names), stopped_at_cap=stopped_at_cap,
               runs=rows)
    doc = json.loads(C.json_text(TR.jsonable(doc)))
    rs = AN.check_runs(json.loads(json.dumps(doc)))
    AN.run_shape(rs["runs"], gate["action"], gate["n"], rs["stopped_at_cap"])
    return doc


# ----------------------------------------------------------------------------- sec. 4.4: the GPU work time

def _time(text):
    """exp07_common.iso's form; ValueError or TypeError otherwise (gpu_work_seconds names the file)."""
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)


def gpu_work_seconds(process_logs):
    """The length (s) of the union of the intervals from each process's process_start to its process_end (or, with no
    process_end, its last row, marked no_process_end), for the roles train, estimate and gputest. Returns seconds,
    the marked processes and the number of intervals. A line that cannot be read stops."""
    procs = {}
    for path in process_logs:
        for i, line in enumerate(Path(path).read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                name, kind, at = row["process"], row["kind"], _time(row["at"])
            except (ValueError, KeyError, TypeError):
                raise StopAndAsk(f"{Path(path).name}: a line cannot be read (JSON, process, kind and an at of "
                                 "exp07_common.iso's form)") from None
            p = procs.setdefault(name, dict(role=None, start=None, end=None, last=None))
            if kind == "process_start":
                p["role"], p["start"] = row.get("role"), at
            elif kind == "process_end":
                p["end"] = at
            p["last"] = at if p["last"] is None or at > p["last"] else p["last"]
    intervals, marked = [], []
    for name, p in sorted(procs.items()):
        if p["start"] is None or p["role"] not in WORK_ROLES:
            continue
        end = p["end"]
        if end is None:
            end = p["last"]
            marked.append(name)
        intervals.append((p["start"], end))
    total, cur = 0.0, None
    for a, b in sorted(intervals):
        if cur is None or a > cur[1]:
            if cur is not None:
                total += (cur[1] - cur[0]).total_seconds()
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        total += (cur[1] - cur[0]).total_seconds()
    return dict(seconds=total, no_process_end=marked, intervals=len(intervals))
