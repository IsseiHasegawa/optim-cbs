"""P1 analysis (spec 1-3): applies the pre-registered P1 criteria of experiments/exp01_pilot/README.md to copies of
the outputs of J1 (check 1-A) and J2 (checks 1-B, 1-C, 1-D). It implements the README and adds, drops or loosens no
criterion. Run on the Mac after both jobs have ended (README clarification of 2026-10-13, option a).

Inputs under --in-dir (copied from Bridges-2, spec 1-3 sec. 2): j1/correctness_summary.json, ledger/<run_id>.json,
ckpt/<run_id>/eval_curve.jsonl, ckpt/<run_id>/final.pt (r1 and r2 runs), final_pt_stat.txt,
slurm/exp01-P1-J1-<j1>.out, slurm/exp01-P1-J2-<j2>.out, sacct.txt; W&B through the public API unless --no-wandb.

Verdicts: PASS, FAIL, NOT CHECKED (a part that was skipped; never counted as PASS). A group fails if any of its
criteria fails, else it is NOT CHECKED if any of them is, else it passes; the same rule gives the overall line
P1: PASS / P1: FAIL / P1: INCOMPLETE, exit code 0 / 1 / 2. Exit code 3: no verdict (an argument error, an input that
cannot be read, or a constant of this script that disagrees with the README).
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import train as T  # noqa: E402
from check_correctness import per_tensor_diff  # noqa: E402

ENTITY, PROJECT, GROUP = "hasegawa01-allegheny-college", "soap-cbs", "exp01-pilot-P1-r1"
OPTIMIZERS = ("adamw", "soap", "muon", "klsoap")
# J2's runs in job order (README "Jobs and runs"; spec 1-2 sec. 3.3); n is the number in the J2 log.
J2_RUNS = (("adamw", "r1"), ("adamw", "nodiag"), ("adamw", "r2"), ("soap", "r1"), ("soap", "r2"), ("muon", "r1"),
           ("muon", "r2"), ("klsoap", "r1"), ("klsoap", "nodiag"), ("klsoap", "r2"))
J1_CHILD_CAP = 0.05
STEPS, B, L = 100, 16, 1024
# README "Evaluation setting": P, the 1x horizon in tokens, D = 2000 and the point steps of a 100-step run.
P_README, HORIZON_TOKENS_README, EVAL_DIVISIONS, EVAL_STEPS_README = 33_460_992, 669_220_864, 2000, (21, 41, 62, 82)
KEEP, EVERY_K = 0.03, 0.10  # README 1-D thresholds
PASS, FAIL, NOT_CHECKED = "PASS", "FAIL", "NOT CHECKED"
EXIT = {PASS: 0, FAIL: 1, NOT_CHECKED: 2}
OVERALL = {PASS: "PASS", FAIL: "FAIL", NOT_CHECKED: "INCOMPLETE"}
LOG_LINE = re.compile(r"run (\d+) (\S+) (\S+) exit (-?\d+)")


class ScriptError(Exception):
    """No verdict can be given (exit 3)."""


class Parser(argparse.ArgumentParser):
    def error(self, message):  # exit codes 0-2 are verdicts
        self.print_usage(sys.stderr)
        self.exit(3, f"{self.prog}: error: {message}\n")


def run_id(method, tag, j2):
    return f"{GROUP}_{method}_B{B}_ot1_s101_j{j2}_{tag}"


def expected_eval_steps():
    """The point-evaluation steps of a 100-step run, from train.py's own functions; they must equal the README's."""
    S, _ = T.horizon_steps(P_README, B, L, 1, 0.0)
    steps = tuple(sorted(u for u in T.token_points(S * B * L, B * L, EVAL_DIVISIONS) if u <= STEPS))
    if S * B * L != HORIZON_TOKENS_README or steps != EVAL_STEPS_README:
        raise ScriptError(f"computed horizon {S * B * L} tokens and steps {steps}; the README says "
                          f"{HORIZON_TOKENS_README} and {EVAL_STEPS_README}")
    return steps


def read_wandb(entity, project, group):
    """{run name: [{step: train/loss}, one per W&B run of that name]} for the runs of the group. The only W&B access of
    this script (public API), so that the tests can replace it."""
    import wandb
    out = {}
    for run in wandb.Api().runs(f"{entity}/{project}", filters={"group": group}):
        rows = run.scan_history(keys=["_step", "train/loss"])
        out.setdefault(run.name, []).append({int(r["_step"]): r["train/loss"] for r in rows})
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Inputs:
    """Files under --in-dir. Every read goes through here, so that the output lists each file with its sha256 (null for
    a file that was looked for and is missing)."""

    def __init__(self, root):
        self.root, self.sha256 = Path(root), {}

    def get(self, rel):
        path = self.root / rel
        if rel not in self.sha256:
            self.sha256[rel] = sha256_file(path) if path.is_file() else None
        return path if path.is_file() else None

    def text(self, rel):
        path = self.get(rel)
        return None if path is None else path.read_text()

    def json(self, rel):
        text = self.text(rel)
        return None if text is None else json.loads(text)

    def jsonl(self, rel):
        text = self.text(rel)
        return None if text is None else [json.loads(line) for line in text.splitlines() if line.strip()]


def criterion(cid, ok, value, source, note=None):
    """ok is True, False or None (not checked)."""
    c = dict(id=cid, verdict=NOT_CHECKED if ok is None else PASS if ok else FAIL, value=value, source=source)
    if note:
        c["note"] = note
    return c


def combine(criteria):
    verdicts = {c["verdict"] for c in criteria}
    return FAIL if FAIL in verdicts else NOT_CHECKED if NOT_CHECKED in verdicts else PASS


def absdiff(a, b):
    return None if a is None or b is None else abs(a - b)


def missing_note(rel, obj):
    return None if obj is not None else f"{rel} missing"


# ----------------------------------------------------------------------------- inputs other than ledger and curves

def read_sacct(inp):
    """{job id: row} from `sacct -X -P` output (header line, '|'-separated)."""
    text = inp.text("sacct.txt")
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return {}
    header = lines[0].split("|")
    return {r["JobID"]: r for r in (dict(zip(header, line.split("|"))) for line in lines[1:])}


def elapsed_hours(text):
    """sacct Elapsed, [D-][HH:]MM:SS, in hours."""
    days, _, clock = text.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return (int(days) if days else 0) * 24 + seconds / 3600


def su_per_job(sacct, jobs):
    """SU from sacct: elapsed x 2 on H100 (one GPU per job; CLAUDE.md sec. 4.2)."""
    out = {}
    for name, job in jobs:
        row = sacct.get(str(job))
        if row is None:
            out[name] = dict(job=job, su=None, note="job not in sacct.txt", source="sacct.txt")
            continue
        hours = elapsed_hours(row["Elapsed"])
        out[name] = dict(job=job, state=row.get("State"), exit_code=row.get("ExitCode"), elapsed=row["Elapsed"],
                         node=row.get("NodeList"), gpu_hours=hours, su=hours * T.SU_PER_GPU_HOUR["H100"],
                         source="sacct.txt")
    known = [v["su"] for v in out.values() if v["su"] is not None]
    out["total_su"] = sum(known) if len(known) == len(jobs) else None
    return out


def read_j2_log(inp, rel):
    """{(n, run tag, optimizer): [exit codes]} from the lines 'run <n> <tag> <optimizer> exit <code>'."""
    exits = collections.defaultdict(list)
    for line in (inp.text(rel) or "").splitlines():
        m = LOG_LINE.fullmatch(line.strip())
        if m:
            exits[(int(m[1]), m[2], m[3])].append(int(m[4]))
    return exits


def read_final_pt_stat(inp):
    """{run_id: size in bytes} of the final.pt files listed by `stat -c '%n %s'`."""
    sizes = {}
    for line in (inp.text("final_pt_stat.txt") or "").splitlines():
        if line.strip():
            name, size = line.strip().rsplit(" ", 1)
            if Path(name).name == "final.pt":
                sizes[Path(name).parent.name] = int(size)
    return sizes


def j1_children(inp, j1):
    """The J1 child runs' ledger records (slurm_job_id of J1), reported and not judged."""
    recs = [inp.json(f"ledger/{p.name}") for p in sorted((inp.root / "ledger").glob("*.json"))]
    recs = [r for r in recs if str(r.get("slurm_job_id")) == str(j1)]
    count = lambda key: dict(collections.Counter(str(r.get(key)) for r in recs))
    return dict(count=len(recs), status=count("status"), role=count("role"), experiment=count("experiment"),
                source=f"ledger/*.json with slurm_job_id {j1}")


# ----------------------------------------------------------------------------- 1-A

def check_1a(inp, sacct, j1):
    rel = "j1/correctness_summary.json"
    summary = inp.json(rel)
    note = missing_note(rel, summary)
    summary = summary or {}
    rows = {r.get("optimizer"): r for r in summary.get("results", [])}
    crits = []
    for opt in OPTIMIZERS:
        row = rows.get(opt)
        for key in ("resume_ok", "accum_ok", "learning_ok", "passed"):
            value = row.get(key) if row else None
            crits.append(criterion(f"1-A {opt}: {key}", value is True, value, f"{rel} results[{opt}].{key}",
                                   note or (None if row else f"no row for {opt}")))
    settings = summary.get("settings") or {}
    crits.append(criterion("1-A: all_passed", summary.get("all_passed") is True, summary.get("all_passed"),
                           f"{rel} all_passed", note))
    crits.append(criterion("1-A: settings.wandb_group", settings.get("wandb_group") == GROUP,
                           settings.get("wandb_group"), f"{rel} settings.wandb_group", note))
    crits.append(criterion("1-A: settings.child_cap_gpu_hours", settings.get("child_cap_gpu_hours") == J1_CHILD_CAP,
                           settings.get("child_cap_gpu_hours"), f"{rel} settings.child_cap_gpu_hours", note))
    row = sacct.get(str(j1)) or {}
    return dict(verdict=combine(crits), criteria=crits, rows=[rows[o] for o in OPTIMIZERS if o in rows],
                sacct=dict(state=row.get("State"), exit_code=row.get("ExitCode"), source="sacct.txt"))


# ----------------------------------------------------------------------------- 1-B

def check_1b(inp, n, opt, tag, rid, ctx):
    item = f"1-B run {n} {opt} {tag}"
    led_rel, curve_rel = f"ledger/{rid}.json", f"ckpt/{rid}/eval_curve.jsonl"
    led, curve = inp.json(led_rel), inp.jsonl(curve_rel)
    note = missing_note(led_rel, led)
    led = led or {}
    tp = led.get("throughput") or {}
    crits = []

    exits = ctx["log_exits"].get((n, tag, opt), [])
    value = dict(log_exit=exits, status=led.get("status"), steps_done=tp.get("steps_done"))
    ok = exits == [0] and value["status"] == "complete" and value["steps_done"] == STEPS
    crits.append(criterion(f"{item}: 1", ok, value, f"{ctx['log_rel']} 'run {n} {tag} {opt} exit <code>'; {led_rel} "
                                                    "status, throughput.steps_done", note))

    first, final = tp.get("first_train_loss"), tp.get("final_train_loss")
    crits.append(criterion(f"{item}: 2", first is not None and final is not None and final < first,
                           dict(first_train_loss=first, final_train_loss=final),
                           f"{led_rel} throughput.first_train_loss, throughput.final_train_loss", note))

    nulls = [k for k in T.REQUIRED_AT_START if led.get(k) is None]
    crits.append(criterion(f"{item}: 3", bool(led) and not nulls, dict(null_or_missing=nulls),
                           f"{led_rel} fields of train.REQUIRED_AT_START", note))

    wandb = ctx["wandb"]
    crits.append(criterion(f"{item}: 4", None if wandb is None else rid in wandb,
                           None if wandb is None else dict(wandb_runs_named_run_id=len(wandb.get(rid, []))),
                           f"W&B API {ENTITY}/{PROJECT} group {GROUP}", "--no-wandb" if wandb is None else None))

    crits.append(criterion(f"{item}: 5", led.get("protocol_revision") == ctx["commit"],
                           led.get("protocol_revision"), f"{led_rel} protocol_revision (expected --commit)", note))

    points = sorted(line.get("step") for line in curve or [] if line.get("kind") == "point")
    n_full = sum(line.get("kind") == "final_dev_full_fp32" for line in curve or [])
    full = led.get("final_val_loss_full_fp32")
    size = ctx["final_pt_sizes"].get(rid)
    ok = (points == list(ctx["expected_steps"]) and n_full == 1 and full is not None and size is not None
          and size > 0)
    crits.append(criterion(f"{item}: 6", ok, dict(point_steps=points, final_dev_full_fp32_lines=n_full,
                                                  final_val_loss_full_fp32=full, final_pt_size=size),
                           f"{curve_rel}; {led_rel} final_val_loss_full_fp32; final_pt_stat.txt",
                           missing_note(curve_rel, curve) or note))
    return dict(n=n, optimizer=opt, tag=tag, run_id=rid, verdict=combine(crits), criteria=crits)


# ----------------------------------------------------------------------------- 1-C

def comparable(led):
    tp = led.get("throughput") or {}
    return dict(steps_done=tp.get("steps_done"), tokens_seen=tp.get("tokens_seen"),
                train_seqs_consumed=led.get("train_seqs_consumed"), data_manifest_hash=led.get("data_manifest_hash"),
                optimizer_config_hash=led.get("optimizer_config_hash"), lr_schedule_hash=led.get("lr_schedule_hash"))


def train_loss_diff(wandb, rids):
    source = f"W&B API train/loss of {rids['r1']} and {rids['r2']}"
    if wandb is None:
        return dict(value=None, not_checked=True, note="--no-wandb", source=source)
    hists = {t: wandb.get(rids[t], []) for t in rids}
    if any(len(h) != 1 for h in hists.values()):
        return dict(value=None, note=f"W&B runs with the run_id as name: r1 {len(hists['r1'])}, r2 {len(hists['r2'])}",
                    source=source)
    h1, h2 = hists["r1"][0], hists["r2"][0]
    if not h1 or set(h1) != set(h2):
        return dict(value=None, note=f"logged steps differ: r1 {sorted(h1)}, r2 {sorted(h2)}", source=source)
    if any(h[s] is None for h in (h1, h2) for s in h):
        return dict(value=None, note="a null train/loss", source=source)
    return dict(value=max(abs(h1[s] - h2[s]) for s in h1), steps=sorted(h1), source=source)


def val_loss_diff(curves, rids):
    source = f"ckpt/<run_id>/eval_curve.jsonl point lines of {rids['r1']} and {rids['r2']}"
    if any(c is None for c in curves.values()):
        return dict(value=None, note="eval_curve.jsonl missing", source=source)
    pts = {t: {line.get("step"): line.get("val/loss") for line in c if line.get("kind") == "point"}
           for t, c in curves.items()}
    p1, p2 = pts["r1"], pts["r2"]
    if not p1 or set(p1) != set(p2):
        return dict(value=None, note=f"point steps differ: r1 {sorted(p1)}, r2 {sorted(p2)}", source=source)
    if any(p[s] is None for p in (p1, p2) for s in p):
        return dict(value=None, note="a null val/loss", source=source)
    return dict(value=max(abs(p1[s] - p2[s]) for s in p1), steps=sorted(p1), source=source)


def weight_diff(inp, rids):
    """check_correctness.per_tensor_diff of the final weights, r1 as the reference."""
    rels = {t: f"ckpt/{rids[t]}/final.pt" for t in rids}
    source = f"{rels['r1']}, {rels['r2']} (model state dicts)"
    paths = {t: inp.get(rel) for t, rel in rels.items()}
    if any(p is None for p in paths.values()):
        return dict(value=None, tensor=None, note="final.pt missing", source=source)
    named = {t: [("model." + k, v) for k, v in torch.load(p, map_location="cpu", weights_only=False)["model"].items()]
             for t, p in paths.items()}
    try:
        d, name = per_tensor_diff(named["r1"], named["r2"])
    except AssertionError as e:
        return dict(value=None, tensor=None, note=f"state dicts differ in structure: {e}", source=source)
    return dict(value=d, tensor=name, source=source)


def check_1c(inp, method, j2, wandb):
    item = f"1-C {method}"
    rids = {t: run_id(method, t, j2) for t in ("r1", "r2")}
    led = {t: inp.json(f"ledger/{rid}.json") for t, rid in rids.items()}
    curves = {t: inp.jsonl(f"ckpt/{rid}/eval_curve.jsonl") for t, rid in rids.items()}
    notes = "; ".join(filter(None, [missing_note(f"ledger/{rids[t]}.json", led[t]) for t in rids]
                                  + [missing_note(f"ckpt/{rids[t]}/eval_curve.jsonl", curves[t]) for t in rids]))
    crits = []

    stop = {t: dict(status=(led[t] or {}).get("status"), nonfinite_fields=(led[t] or {}).get("nonfinite_fields"),
                    null_val_loss=None if curves[t] is None else sum(x.get("val/loss") is None for x in curves[t]))
            for t in rids}
    ok = all(led[t] is not None and curves[t] is not None and v["status"] != "diverged"
             and v["nonfinite_fields"] == [] and v["null_val_loss"] == 0 for t, v in stop.items())
    crits.append(criterion(f"{item}: 1", ok, stop, "ledger status, nonfinite_fields; eval_curve.jsonl val/loss",
                           notes or None))

    fields = {t: comparable(led[t] or {}) for t in rids}
    evals = {t: None if curves[t] is None else [[x.get("kind"), x.get("step"), x.get("tokens")] for x in curves[t]]
             for t in rids}
    # A null on both sides is not an equal value.
    differ = [k for k in fields["r1"] if fields["r1"][k] is None or fields["r1"][k] != fields["r2"][k]]
    if evals["r1"] is None or evals["r1"] != evals["r2"]:
        differ.append("eval_points (kind, step, tokens)")
    crits.append(criterion(f"{item}: 2", not differ, dict(r1=fields["r1"], r2=fields["r2"], differ=differ),
                           "ledger throughput.steps_done, throughput.tokens_seen, train_seqs_consumed, the three "
                           "hashes; eval_curve.jsonl (kind, step, tokens)", notes or None))

    finals = {t: ((led[t] or {}).get("throughput") or {}).get("final_train_loss") for t in rids}
    fulls = {t: (led[t] or {}).get("final_val_loss_full_fp32") for t in rids}
    recorded = dict(
        final_train_loss_abs_diff=dict(value=absdiff(finals["r1"], finals["r2"]),
                                       source="ledger throughput.final_train_loss"),
        train_loss_max_abs_diff=train_loss_diff(wandb, rids),
        val_loss_max_abs_diff=val_loss_diff(curves, rids),
        final_val_loss_full_fp32_abs_diff=dict(value=absdiff(fulls["r1"], fulls["r2"]),
                                               source="ledger final_val_loss_full_fp32"),
        final_weights_max_rel_diff=weight_diff(inp, rids),
    )
    return dict(method=method, run_ids=rids, verdict=combine(crits), criteria=crits, recorded=recorded)


# ----------------------------------------------------------------------------- 1-D

def overhead(r1, r2, nodiag):
    """README 1-D: mean(step_time_median_s of r1, r2) / step_time_median_s(nodiag) - 1."""
    return (r1 + r2) / 2 / nodiag - 1


def decide(larger_overhead):
    if larger_overhead <= KEEP:
        return "keep per-step diagnostics"
    if larger_overhead <= EVERY_K:
        return "compute every k steps"
    return "redesign"


def check_1d(inp, j2):
    methods = {}
    for m in ("adamw", "klsoap"):
        med = {t: ((inp.json(f"ledger/{run_id(m, t, j2)}.json") or {}).get("throughput") or {}).get(
            "step_time_median_s") for t in ("r1", "r2", "nodiag")}
        entry = dict(step_time_median_s=med, source="ledger throughput.step_time_median_s")
        if any(v is None for v in med.values()):
            entry.update(overhead=None, r1_r2_rel_diff=None, note="a step-time median is null or missing")
        else:
            mean = (med["r1"] + med["r2"]) / 2
            entry.update(overhead=overhead(med["r1"], med["r2"], med["nodiag"]),
                         r1_r2_rel_diff=abs(med["r1"] - med["r2"]) / mean)
        methods[m] = entry
    values = [e["overhead"] for e in methods.values()]
    larger = None if None in values else max(values)
    return dict(methods=methods, larger_overhead=larger, decision=None if larger is None else decide(larger),
                thresholds=dict(keep=KEEP, every_k=EVERY_K))


# ----------------------------------------------------------------------------- output

def fmt(v):
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def table(headers, rows):
    rows = [[fmt(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()
    return "\n".join([line(headers)] + [line(r) for r in rows])


def report(res):
    out = [f"P1 check: commit {res['commit']}, J1 {res['j1_job']}, J2 {res['j2_job']}, input {res['inputs']['in_dir']}"
           f", W&B {'on' if res['wandb'] else 'off (--no-wandb)'}", ""]
    a = res["1-A"]
    out.append(f"1-A correctness (J1; sacct State {fmt(a['sacct']['state'])}, ExitCode {fmt(a['sacct']['exit_code'])})")
    by_id = {c["id"]: c for c in a["criteria"]}
    rows = {r["optimizer"]: r for r in a["rows"]}
    out.append(table(["optimizer", "resume_ok", "accum_ok", "learning_ok", "passed", "noise_floor", "resume_diff",
                      "resume_diff_tensor", "grad_accum_diff", "grad_accum_diff_tensor"],
                     [[o] + [by_id[f"1-A {o}: {k}"]["verdict"] for k in ("resume_ok", "accum_ok", "learning_ok",
                                                                         "passed")]
                      + [rows.get(o, {}).get(k) for k in ("noise_floor", "resume_diff", "resume_diff_tensor",
                                                          "grad_accum_diff", "grad_accum_diff_tensor")]
                      for o in OPTIMIZERS]))
    for k in ("all_passed", "settings.wandb_group", "settings.child_cap_gpu_hours"):
        c = by_id[f"1-A: {k}"]
        out.append(f"{k} = {fmt(c['value'])}: {c['verdict']}")
    out += [f"1-A: {a['verdict']}", ""]

    out.append("1-B production-path runs (J2): criteria 1-6 of the README")
    out.append(table(["n", "optimizer", "tag", "1", "2", "3", "4", "5", "6", "1-B"],
                     [[r["n"], r["optimizer"], r["tag"]] + [c["verdict"] for c in r["criteria"]] + [r["verdict"]]
                      for r in res["1-B"]["runs"]]))
    for r in res["1-B"]["runs"]:
        for c in r["criteria"]:
            if c["verdict"] == FAIL:
                out.append(f"  {c['id']} FAIL: {json.dumps(c['value'])}" + (f" ({c['note']})" if "note" in c else ""))
    out += [f"1-B: {res['1-B']['verdict']}", ""]

    out.append("1-C reproducibility, r1 vs r2 (1 stop condition, 2 exact equality; 3 recorded only)")
    show = lambda q: "NOT CHECKED" if q.get("not_checked") else fmt(q["value"])
    out.append(table(["method", "1", "2", "1-C", "|d final train|", "max|d train/loss|", "max|d val/loss|",
                      "|d full fp32|", "weights max rel", "tensor"],
                     [[m["method"]] + [c["verdict"] for c in m["criteria"]] + [m["verdict"]]
                      + [show(m["recorded"][k]) for k in ("final_train_loss_abs_diff", "train_loss_max_abs_diff",
                                                          "val_loss_max_abs_diff",
                                                          "final_val_loss_full_fp32_abs_diff",
                                                          "final_weights_max_rel_diff")]
                      + [m["recorded"]["final_weights_max_rel_diff"]["tensor"]] for m in res["1-C"]["methods"]]))
    for m in res["1-C"]["methods"]:
        for c in m["criteria"]:
            if c["verdict"] == FAIL:
                out.append(f"  {c['id']} FAIL: {json.dumps(c['value'])}" + (f" ({c['note']})" if "note" in c else ""))
        for k, q in m["recorded"].items():
            if q.get("note") and not q.get("not_checked"):
                out.append(f"  {m['method']} {k}: null ({q['note']})")
    out += [f"1-C: {res['1-C']['verdict']}", ""]

    d = res["1-D"]
    out.append("1-D diagnostic overhead (step_time_median_s; a decision, not a pass/fail)")
    out.append(table(["method", "r1", "r2", "nodiag", "overhead", "|r1-r2|/mean"],
                     [[m] + [e["step_time_median_s"][t] for t in ("r1", "r2", "nodiag")]
                      + [e["overhead"], e["r1_r2_rel_diff"]] for m, e in d["methods"].items()]))
    out += [f"decision (larger overhead {fmt(d['larger_overhead'])}): {fmt(d['decision'])}", ""]

    ch = res["j1_children"]
    out.append(f"J1 child runs (reported, not judged): {ch['count']} ledger records; status {ch['status']}; "
               f"role {ch['role']}; experiment {ch['experiment']}")
    su = res["su"]
    out.append("SU (sacct, elapsed x 2 on H100): " + "; ".join(
        f"{k} {fmt(v.get('su'))} ({v.get('elapsed', v.get('note'))}, {fmt(v.get('state'))} {fmt(v.get('exit_code'))}, "
        f"{fmt(v.get('node'))})" for k, v in su.items() if k != "total_su") + f"; total {fmt(su['total_su'])}")
    out.append("")
    o = res["overall"]
    detail = "; ".join(filter(None, [o["failed"] and "failed: " + ", ".join(o["failed"]),
                                     o["not_checked"] and "not checked: " + ", ".join(o["not_checked"])]))
    out.append(f"P1: {o['verdict']}" + (f" ({detail})" if detail else ""))
    return "\n".join(out)


def main(argv=None):
    p = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P1"))
    p.add_argument("--j1-job", type=int, default=49111397)
    p.add_argument("--j2-job", type=int, default=49111398)
    p.add_argument("--commit", required=True, help="full hash of main at submission (9f882e7...)")
    p.add_argument("--out", default=str(REPO / "experiments" / "exp01_pilot" / "results" / "p1_verdict.json"))
    p.add_argument("--no-wandb", action="store_true", help="skip the W&B parts; they are reported NOT CHECKED")
    args = p.parse_args(argv)
    # protocol_revision is the full hash; a short one would fail every run's criterion 5.
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    out = Path(args.out)
    if out.exists():
        p.error(f"{out} exists; an earlier verdict is never overwritten")
    if not Path(args.in_dir).is_dir():
        p.error(f"--in-dir {args.in_dir} is not a directory")
    expected = expected_eval_steps()
    inp = Inputs(args.in_dir)
    wandb = None if args.no_wandb else read_wandb(ENTITY, PROJECT, GROUP)
    sacct = read_sacct(inp)
    log_rel = f"slurm/exp01-P1-J2-{args.j2_job}.out"
    inp.get(f"slurm/exp01-P1-J1-{args.j1_job}.out")  # listed with its sha256; nothing in it is judged
    ctx = dict(commit=args.commit, wandb=wandb, expected_steps=expected, log_rel=log_rel,
               log_exits=read_j2_log(inp, log_rel), final_pt_sizes=read_final_pt_stat(inp))

    res = dict(script="experiments/exp01_pilot/p1_check.py", spec="specs/exp01/1-3_p1_check.md",
               checked_at=T.iso_time(time.time()), commit=args.commit, j1_job=args.j1_job, j2_job=args.j2_job,
               wandb=not args.no_wandb, expected_eval_steps=list(expected))
    res["1-A"] = check_1a(inp, sacct, args.j1_job)
    runs = [check_1b(inp, n, opt, tag, run_id(opt, tag, args.j2_job), ctx) for n, (opt, tag) in enumerate(J2_RUNS, 1)]
    res["1-B"] = dict(verdict=combine([c for r in runs for c in r["criteria"]]), runs=runs)
    methods = [check_1c(inp, m, args.j2_job, wandb) for m in OPTIMIZERS]
    res["1-C"] = dict(verdict=combine([c for m in methods for c in m["criteria"]]), methods=methods)
    res["1-D"] = check_1d(inp, args.j2_job)
    res["j1_children"] = j1_children(inp, args.j1_job)
    res["su"] = su_per_job(sacct, [("J1", args.j1_job), ("J2", args.j2_job)])
    judged = res["1-A"]["criteria"] + [c for r in runs for c in r["criteria"]] + [c for m in methods
                                                                                  for c in m["criteria"]]
    verdict = combine(judged)
    res["overall"] = dict(verdict=OVERALL[verdict], failed=[c["id"] for c in judged if c["verdict"] == FAIL],
                          not_checked=[c["id"] for c in judged if c["verdict"] == NOT_CHECKED])
    res["inputs"] = dict(in_dir=str(Path(args.in_dir).resolve()), sha256=inp.sha256,
                         wandb=None if wandb is None else dict(group=GROUP, run_names=sorted(wandb)))

    found = []
    clean = T.finite_or_null(res, "", found)  # strict JSON, as the ledger (spec 0-4 sec. 3.2.6)
    clean["nonfinite_fields"] = found
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    print(report(res))
    print(f"verdict written to {out}")
    return EXIT[verdict]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # no verdict: keep the exit codes 0-2 for verdicts
        traceback.print_exc()
        sys.exit(3)
