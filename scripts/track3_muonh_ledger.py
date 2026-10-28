"""Ledger records of exp03 stream M stage 0 (spec 11-2 sec. 6, todo/todo9.md stage 0). Standard library only, so that
the login node can read them too; scripts/track3_ledger.py and scripts/track3_sweep_ledger.py are imported, not
changed. The recheck's ledger follows scripts/track3_check42_ledger.py (no Track 3 log, so not finish_path).

One run = one ledger, $PROJECT/ledger/runs/<run_id>.json, run_id exp03-step5-muonh-s0_<role>_B<batch tokens>_K<steps>
_j<jobid> (the recheck's B and K are its parent's). One job runs one role, except the det job: det-orig, then det-copy.
The job units are dang, rec37, det and recheck (job name exp03-todo9-s0-<unit>).
    run-id     --role <role> --job-id <job>
    cap-h      --unit <unit>: the time limit in hours (sec. 6 table)
    save-steps --role <role>: the save steps, comma-separated, or nothing
    precheck   --unit <unit> [--retry-of <job>] [--diagnostic] [--no-parent]: the code's SHA-256 (CODE_FILES) equals
               that of every stage-0 ledger that is not invalid; no complete run of the unit, a second run for
               diagnosis not counted (--diagnostic, with --retry-of, is one, marked as not used for the verdicts); no
               running ledger of the unit; a failed or stopped ledger of the unit (not invalid) makes --retry-of
               required, and it names the latest such job (revision 2 item 4); a retry only of a job that is failed,
               stopped or invalid or never started a role; for recheck, the parent (latest det-copy) complete, the
               det job's comparison pass and det-copy's blind_check (--expect-steps 1,125) gate_ok (exit 0 without the
               coarse range, revision 1 item 3), unless --no-parent (the submit's check while det is in the queue)
    start      --role <role> ... --env K=V ...: the protocol 13.2 fields and those of sec. 6; the settings given must be
               the role's (sec. 3); refused if the precheck fails, except for recheck, whose ledger is written with
               precheck_ok false and is then finished as stopped without computing anything
    finish     --run-id <id> (--torchrun-exit <code> | --recheck-exit <code>) [--stopped-cap] [--stopped]: a training
               or det run from its Track 3 log, saves and end (finish_path), as complete, failed or stopped; the
               recheck from its own output; --stopped closes a run stopped by hand (scancel) before invalidate
    record     --run-id <id> [--check-exit ...] [--blind-exit ...] [--compare-verdict ...] [--tree-clean-at-end ...]:
               the results after finish, in their own fields, never in status (each written once); --blind-path also
               writes blind_gate_ok, read from that output
    close      --run-id <id>: sec. 5.2, <run dir>/closed.tgz of the closed files and its SHA-256 in closed_sha256
    latest     --role <role>: the latest ledger of the role that is neither invalid nor diagnostic
    invalidate <run_id> --reason <text>: invalid and the reason in the ledger, then the W&B tag invalid; a running
               ledger is refused (finish --stopped first)
    add-note   --run-id <id> --text <text>: a line added to status_note

No ledger field holds an estimate, an NS value, a squared gradient norm or the text of a reason (sec. 5.2): every write
refuses a record with a key of CLOSED_KEYS at any depth, and the W&B upload checks the same.
"""
import argparse
import hashlib
import json
import re
import struct
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_hparams as HP  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, now_text, parse_versions, read_ledger, sha256_file, write_ledger,
)

REPO = SL.REPO
EXPERIMENT, TODO, STAGE = "exp03", "todo9", "s0"
GROUP_S0 = "exp03-step5-muonh-s0"
MAX_ID = 64
MODEL_PARAMETERS = SL.MODEL_PARAMETERS  # #37's GPT is #36's (spec 11-1 sec. 1.1)
B, K = 524288, 3250  # every stage-0 run is 1x (spec 11-2 sec. 3)
COPY = "scripts/track3_sweep37_tuned.py"
ORIG = "third_party/modded_nanogpt/track3_37_muonh.py"
# Spec 11-2 sec. 6: the files whose SHA-256 every stage-0 ledger records and the precheck compares
CODE_FILES = (COPY, "scripts/track3_sweep_common.py", "scripts/track3_muonh_hparams.py",
              "scripts/track3_sweep37_cbs.py", "scripts/track3_cbs_probe.py", "scripts/track3_cbs_estimators.py",
              ORIG, "scripts/track3_probe.py", "scripts/track3_probe_compare.py", "scripts/track3_muonh_recheck.py",
              "scripts/track3_muonh_blind_check.py", "scripts/track3_gns_probe.py")
# Revision 1 item 7: recorded in recorded_sha256, never compared by the precheck
RECORDED_FILES = ("scripts/track3_muonh_ledger.py", "scripts/track3_muonh_check.py",
                  "scripts/track3_muonh_s0_verdict.py", "scripts/upload_track3_muonh_wandb.py")
TABLE_FILE, CBS_FILE = "scripts/track3_muonh_hparams.py", "scripts/track3_sweep37_cbs.py"
ROLES = ("dang", "rec37", "det-orig", "det-copy", "recheck")
UNITS = {"dang": ("dang",), "rec37": ("rec37",), "det": ("det-orig", "det-copy"), "recheck": ("recheck",)}
UNIT_OF = {role: unit for unit, roles in UNITS.items() for role in roles}
RUN_ID = re.compile(rf"^{GROUP_S0}_(?P<role>dang|rec37|det-orig|det-copy|recheck)_B(?P<batch>[0-9]+)"
                    r"_K(?P<steps>[0-9]+)_j(?P<job>[0-9]+)$")
PROBE_STEPS, PROBE_STOP, PROBE_SEED = (0, 1, 2, 3, 10, 50, 125, 250), 250, 1  # track3_probe.py's defaults
CUBLAS = ":4096:8"
RECHECK_STEPS = (1, 125)
PROBE_SEQ_TOKENS = 8192 * 1024  # one probe of the recheck
RETRYABLE = ("failed", "stopped")

# Spec 11-2 sec. 6 (decision 16-4): T in seconds per job, the cap ceil((1.3 T + 900) / 3600) h; det's cap is the larger
# of that and TODO2's 2 h (revision 1 item 4; the formula alone gives 1 h for its 25 minutes).
T_SECONDS = {"dang": 99 * 60, "rec37": 64 * 60, "det": 25 * 60, "recheck": 15 * 60}
CAP_FLOOR_H = {"det": 2}
STAGE_LIMIT_SU = 20  # decision 16-5: retries, a second run for diagnosis and run 1 again included

# Spec 11-2 sec. 3: the settings of each role, as the job exports them (paths and caches are checked apart)
_SWEEP_1X = {"SWEEP_BATCH_TOKENS": str(B), "SWEEP_TRAIN_STEPS": str(K), "SWEEP_RECORD": "1"}
ROLE_TABLE = {
    "dang": dict(ledger_role="step5_muonh_s0", method="muonh_dang_tuned", mode="prod", setting="dang", code=COPY,
                 seed_role="repro", env={**_SWEEP_1X, "MUONH_SETTING": "dang", "MUONH_PROBE": "grid",
                                         "MUONH_TRAIN_CBS": "grid", "MUONH_NS": "off",
                                         "MUONH_CBS_DETERMINISM": "keep",
                                         "SWEEP_SAVE_STEPS": ",".join(map(str, HP.save_steps(K)))}),
    "rec37": dict(ledger_role="step5_muonh_s0", method="muonh37", mode="prod", setting="rec37", code=COPY,
                  seed_role="repro", env={**_SWEEP_1X, "MUONH_SETTING": "rec37", "MUONH_PROBE": "off",
                                          "MUONH_TRAIN_CBS": "off", "MUONH_NS": "off"}),
    "det-orig": dict(ledger_role="step5_muonh_s0_det_orig", method="muonh37", mode="det", setting=None, code=ORIG,
                     seed_role="verify", env={"PROBE_DETERMINISTIC": "1", "PROBE_SEED": str(PROBE_SEED)}),
    "det-copy": dict(ledger_role="step5_muonh_s0_det_copy", method="muonh37", mode="det", setting="rec37", code=COPY,
                     seed_role="verify", env={"PROBE_DETERMINISTIC": "1", "PROBE_SEED": str(PROBE_SEED), **_SWEEP_1X,
                                              "MUONH_SETTING": "rec37", "MUONH_PROBE": "steps",
                                              "MUONH_TRAIN_CBS": "steps", "MUONH_CBS_STEPS": "1,125",
                                              "MUONH_CBS_DETERMINISM": "keep", "SWEEP_SAVE_STEPS": "1,125"}),
    "recheck": dict(ledger_role="step5_muonh_s0_recheck", method="muonh37", mode="det", setting="rec37",
                    code="scripts/track3_muonh_recheck.py", seed_role="verify", env={}),
}
PATH_KEYS = ("PROBE_TARGET", "PROBE_OUT", "SWEEP_SAVE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
# Sec. 5.2: keys that hold estimates, NS values, squared gradient norms or the text of reasons in the cbs_* records
# and metrics.jsonl; none may appear in a ledger (its fields go to the W&B config)
CLOSED_KEYS = ("estimates", "matrices", "ns", "alg1", "alg1_terms", "first_mb_sqsum", "batch_sqsum", "reason",
               "reasons", "note", "corr_note")
# The MUONH_* settings (track3_sweep37_cbs.Config) name the NS record's mode ns; these hold settings, not values.
SETTINGS_PATHS = ("muonh_config", "hparams.muonh_config")
CLOSED_FILES = ("cbs_probe.jsonl", "cbs_train.jsonl", "cbs_ns.jsonl", "metrics.jsonl")  # under SWEEP_OUT
RESULT_FIELDS = ("check_exit", "check_path", "blind_exit", "blind_path", "blind_gate_ok", "blind_expect_steps",
                 "compare_verdict", "compare_path", "tree_clean_at_end")
# the recheck's summary (track3_muonh_recheck.verdict_of) as the ledger keeps it
RECHECK_SUMMARY = ("exact", "class1", "class2", "ns_class", "n_unclassified", "n_excused", "points")
VERDICTS = ("pass", "fail")
# the note of a run whose job ended without closing its ledger (revision 2 item 9: not only scancel)
BY_HAND = ("ended without the job closing its ledger (scancel, a node failure or another end), closed by hand with "
           "finish --stopped")


# ----------------------------------------------------------------------------- names, caps, settings

def check_role(role):
    if role not in ROLES:
        raise LedgerError(f"unknown role {role!r} (only {', '.join(ROLES)})")


def check_unit(unit):
    if unit not in UNITS:
        raise LedgerError(f"unknown job unit {unit!r} (only {', '.join(UNITS)})")


def run_id(role, job):
    check_role(role)
    job = str(job)
    if not re.fullmatch(r"[0-9]+|<jobid>", job):
        raise LedgerError(f"the job id must be digits, not {job!r}")
    rid = f"{GROUP_S0}_{role}_B{B}_K{K}_j{job}"
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def job_name(unit):
    check_unit(unit)
    return f"exp03-todo9-s0-{unit}"


def cap_hours(unit):
    """Spec 11-2 sec. 6: ceil((1.3 T + 900) / 3600), in fractions so that a whole hour is not rounded the wrong way."""
    check_unit(unit)
    x = (Fraction(13, 10) * T_SECONDS[unit] + 900) / 3600
    return max(-(-x.numerator // x.denominator), CAP_FLOOR_H.get(unit, 0))


def estimated_gpu_hours(role):
    """T of the role's job in hours; the det job's two runs take half each."""
    unit = UNIT_OF[role]
    return round(T_SECONDS[unit] / 3600 / len(UNITS[unit]), 3)


def save_steps(role):
    """Run 1 saves at track3_muonh_hparams.save_steps(K), det-copy at 1 and 125 (sec. 3); the others save nothing."""
    check_role(role)
    if role == "dang":
        return tuple(HP.save_steps(K))
    if role == "det-copy":
        return RECHECK_STEPS
    return ()


def parse_env(items):
    """{K: V} of --env K=V items; LedgerError on a duplicate or an item without '='."""
    out = {}
    for item in items or ():
        if "=" not in item:
            raise LedgerError(f"--env {item!r} is not K=V")
        k, v = item.split("=", 1)
        if k in out:
            raise LedgerError(f"--env {k} is given twice")
        out[k] = v
    return out


def check_env(role, env, work_dir, rid, project=None):
    """The settings the job exports must be the role's of sec. 3; the paths are those of sec. 4 and 10."""
    settings = {k: v for k, v in env.items() if k not in PATH_KEYS}
    want = ROLE_TABLE[role]["env"]
    if settings != want:
        raise LedgerError(f"{role} runs with {want}, not {settings}")
    work_dir = Path(work_dir)
    paths = {k: env.get(k) for k in PATH_KEYS}
    expect = {"TORCHINDUCTOR_CACHE_DIR": str(work_dir / "inductor_cache"),
              "TRITON_CACHE_DIR": str(work_dir / "triton_cache")}
    if ROLE_TABLE[role]["mode"] == "det" and role != "recheck":
        expect.update(PROBE_TARGET=str(REPO / ROLE_TABLE[role]["code"]), PROBE_OUT=str(work_dir / "probe"))
    for k in ("PROBE_TARGET", "PROBE_OUT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        got, want_k = paths[k], expect.get(k)
        if k == "PROBE_TARGET" and got and want_k:  # the job gives $PWD/..., REPO is resolved
            got, want_k = str(Path(got).resolve()), str(Path(want_k).resolve())
        if got != want_k:
            raise LedgerError(f"{role}: {k} is {paths[k]!r}, {expect.get(k)!r} expected")
    save_dir = paths["SWEEP_SAVE_DIR"]
    if role == "dang":
        if not save_dir or Path(save_dir).name != rid or Path(save_dir).parent.name != "checkpoints" or (
                project is not None and Path(save_dir).parent != Path(project) / "checkpoints"):
            raise LedgerError(f"run 1 saves to $PROJECT/checkpoints/{rid}, not {save_dir!r}")
    elif role == "det-copy":
        if save_dir != str(work_dir / "ckpt"):
            raise LedgerError(f"det-copy saves to {work_dir / 'ckpt'}, not {save_dir!r}")
    elif save_dir is not None:
        raise LedgerError(f"{role} saves nothing, so SWEEP_SAVE_DIR is not given")


def muonh_config(env):
    """The MUONH_* settings as track3_sweep37_cbs.load_config reads them (its defaults: off, keep); None without
    MUONH_SETTING (#37 itself)."""
    if "MUONH_SETTING" not in env:
        return None
    steps = env.get("MUONH_CBS_STEPS")
    return dict(setting=env["MUONH_SETTING"], probe=env.get("MUONH_PROBE", "off"),
                train_cbs=env.get("MUONH_TRAIN_CBS", "off"), ns=env.get("MUONH_NS", "off"),
                cbs_steps=[int(x) for x in steps.split(",")] if steps else [],
                determinism=env.get("MUONH_CBS_DETERMINISM", "keep"))


def sweep_config(env):
    """The SWEEP_* settings as track3_sweep_common.load_config reads them (its defaults); None for #37 itself."""
    if "SWEEP_BATCH_TOKENS" not in env:
        return None
    saves = env.get("SWEEP_SAVE_STEPS")
    return dict(batch_tokens=int(env["SWEEP_BATCH_TOKENS"]), train_steps=int(env["SWEEP_TRAIN_STEPS"]),
                eval_tokens=int(env.get("SWEEP_EVAL_TOKENS", "65536000")),
                record_tokens=int(env.get("SWEEP_RECORD_TOKENS", "13107200")), record=env.get("SWEEP_RECORD") == "1",
                save_steps=[int(x) for x in saves.split(",")] if saves else [], save_dir=env.get("SWEEP_SAVE_DIR"))


def code_files():
    return {rel: sha256_file(REPO / rel) for rel in CODE_FILES}


def recorded_files():
    return {rel: sha256_file(REPO / rel) for rel in RECORDED_FILES}


def code_digest():
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


def reserved_shards(data_dir):
    """The 8 reserved shards (spec 11-1 sec. 6.2: the last 8 of the 103 in name order) with their header tokens."""
    files = sorted(Path(data_dir).glob("fineweb_train_*.bin"))
    if len(files) != 103:
        raise LedgerError(f"{len(files)} train shards in {data_dir}, 103 expected")
    out = []
    for i in range(len(files) - 8, len(files)):
        with open(files[i], "rb") as f:
            head = f.read(1024)
        magic, version, tokens = struct.unpack("<3i", head[:12]) if len(head) == 1024 else (None, None, None)
        if (magic, version) != (20240520, 1):
            raise LedgerError(f"{files[i]}: not a shard header (magic {magic}, version {version})")
        out.append(dict(index=i, file=files[i].name, tokens=tokens))
    return out


def closed_keys(obj, path=""):
    """The paths of the keys of CLOSED_KEYS anywhere in obj, except inside SETTINGS_PATHS."""
    out = []
    if path in SETTINGS_PATHS:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if k in CLOSED_KEYS:
                out.append(p)
            out += closed_keys(v, p)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += closed_keys(v, f"{path}[{i}]")
    return out


def write(path, rec, create=False):
    """write_ledger after the check of sec. 5.2."""
    bad = closed_keys(rec)
    if bad:
        raise LedgerError(f"{rec.get('run_id')}: the ledger would hold closed fields {bad} (spec 11-2 sec. 5.2); "
                          "nothing is written")
    write_ledger(Path(path), rec, create=create)


# ----------------------------------------------------------------------------- reading the ledgers

def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP_S0}_*.json")):
        rec = read_ledger(path)
        if (rec.get("experiment"), rec.get("todo"), rec.get("stage")) == (EXPERIMENT, TODO, STAGE) and \
                rec.get("role_name") in ROLES:
            out.append(rec)
    return out


def valid(ledger_dir):
    return [r for r in load_all(ledger_dir) if not SL.is_invalid(r)]


def latest(ledger_dir, role):
    """The latest ledger of the role (largest job id) that is neither invalid nor a second run for diagnosis."""
    check_role(role)
    recs = [r for r in valid(ledger_dir) if r["role_name"] == role and not r.get("diagnostic")]
    return max(recs, key=lambda r: int(r["job_id"])) if recs else None


def ledger_path(ledger_dir, rid):
    if not RUN_ID.match(rid):
        raise LedgerError(f"{rid} is not a stage-0 run_id")
    return Path(ledger_dir) / f"{rid}.json"


# ----------------------------------------------------------------------------- precheck

def parent_checked(ledger_dir):
    """(det-copy ledger, lines) for the recheck: the latest det-copy is complete, its det job's comparison passed and
    its blind_check with --expect-steps 1,125 has gate_ok true (revision 1 item 3: exit 0 without the coarse range);
    LedgerError otherwise."""
    rec = latest(ledger_dir, "det-copy")
    if rec is None:
        raise LedgerError("no det-copy ledger (neither invalid nor diagnostic): the recheck has no parent")
    orig = [r for r in valid(ledger_dir) if r["role_name"] == "det-orig" and r["job_id"] == rec["job_id"]]
    why = [text for text, bad in (
        (f"status {rec.get('status')!r}, not complete", rec.get("status") != "complete"),
        (f"compare_verdict {rec.get('compare_verdict')!r}, not pass", rec.get("compare_verdict") != "pass"),
        (f"blind_gate_ok {rec.get('blind_gate_ok')!r}, not true", rec.get("blind_gate_ok") is not True),
        (f"blind_expect_steps {rec.get('blind_expect_steps')!r}, not {list(RECHECK_STEPS)}",
         rec.get("blind_expect_steps") != list(RECHECK_STEPS)),
        (f"{len(orig)} complete det-orig ledgers of job {rec['job_id']} (1 expected)",
         [r.get("status") for r in orig] != ["complete"]),
    ) if bad]
    if why:
        raise LedgerError(f"the parent {rec['run_id']} cannot be rechecked: {'; '.join(why)}")
    return rec, [f"parent {rec['run_id']}: complete, comparison pass, blind_check (--expect-steps 1,125) gate_ok"]


def precheck(ledger_dir, unit, retry_of=None, diagnostic=False, parent=True):
    """Spec 11-2 sec. 6 before a job makes anything; returns the lines to print. For recheck, the parent is checked by
    parent_checked unless parent is False (revision 2 item 3: the submit's check while a det job is in the queue)."""
    check_unit(unit)
    retry_of = str(retry_of) if retry_of else None
    if retry_of is not None and not re.fullmatch(r"[0-9]+", retry_of):
        raise LedgerError(f"--retry-of must be a job id, not {retry_of!r}")
    if diagnostic and retry_of is None:
        raise LedgerError("--diagnostic needs --retry-of <jobid>: the run that a second run diagnoses")
    lines = []
    recs = valid(ledger_dir)
    now = code_files()
    differ = [r["run_id"] for r in recs if r.get("code_sha256") != now]
    if differ:
        first = next(r for r in recs if r.get("code_sha256") != now)
        files = sorted(k for k in now if (first.get("code_sha256") or {}).get(k) != now[k])
        raise LedgerError(f"the code differs from stage-0 ledgers {differ} (first: {files})")
    lines.append(f"code sha256 = every stage-0 ledger that is not invalid ({len(recs)})")
    roles = UNITS[unit]
    mine = [r for r in recs if r["role_name"] in roles]
    running = [r["run_id"] for r in mine if r["status"] == "running"]
    if running:
        raise LedgerError(f"running ledgers of {unit}: {running} (a job in the queue, or one to finish with --stopped)")
    jobs = {}
    for r in mine:
        if not r.get("diagnostic"):  # revision 1 item 13: a second run for diagnosis is never the unit's result
            jobs.setdefault(r["job_id"], {})[r["role_name"]] = r
    complete = sorted((j for j, rs in jobs.items()
                       if all(rs.get(x, {}).get("status") == "complete" for x in roles)), key=int)
    if complete and not diagnostic:
        raise LedgerError(f"{unit} is complete in job {', '.join(complete)}; a second run for diagnosis takes "
                          "--diagnostic --retry-of <jobid>")
    open_jobs = sorted({r["job_id"] for r in mine if r["status"] in RETRYABLE}, key=int)
    if open_jobs and retry_of is None:  # revision 1 item 12: protocol 13.2, which run a new one retries
        raise LedgerError(f"{unit} has failed or stopped ledgers in job {', '.join(open_jobs)} (not invalid): a new "
                          f"run is their retry, submitted with todo9_submit.sh retry {open_jobs[-1]} (--retry-of)")
    if open_jobs and retry_of != open_jobs[-1]:  # revision 2 item 4: the retry of the latest of them
        raise LedgerError(f"{unit} has failed or stopped ledgers in job {', '.join(open_jobs)} (not invalid): a new "
                          f"run retries the latest, job {open_jobs[-1]}, not {retry_of}")
    if retry_of is not None:
        of = [r for r in load_all(ledger_dir) if r["job_id"] == retry_of and r["role_name"] in roles]
        if not of:
            raise LedgerError(f"no {unit} ledger of job {retry_of}: nothing to retry")
        if not diagnostic:
            ok = len(of) < len(roles) or any(r["status"] in RETRYABLE or SL.is_invalid(r) for r in of)
            if not ok:
                raise LedgerError(f"job {retry_of} of {unit} is {[r['status'] for r in of]}: only a failed, stopped "
                                  "or invalid run is retried")
        states = ", ".join(f"{r['role_name']}={r['status']}" + (" (invalid)" if SL.is_invalid(r) else "") for r in of)
        lines.append(f"{'second run for diagnosis' if diagnostic else 'retry'} of job {retry_of} ({states})")
    else:
        lines.append(f"no complete, running, failed or stopped {unit} ledger")
    if unit == "recheck" and parent:
        _, more = parent_checked(ledger_dir)
        lines += more
    elif unit == "recheck":
        lines.append("the parent is not checked here (--no-parent): the recheck's job checks it after det")
    return lines


# ----------------------------------------------------------------------------- start

def start_record(ledger_dir, role, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host,
                 env=None, retry_of=None, diagnostic=False, gpu_memory_total=None, gpu_driver=None, project=None,
                 cublas=None, inductor_cache=None, triton_cache=None):
    """The ledger of one run at its start (sec. 6); LedgerError, nothing written, if a setting or a check fails."""
    check_role(role)
    unit = UNIT_OF[role]
    if cap_h != cap_hours(unit):
        raise LedgerError(f"the time limit of {unit} is {cap_hours(unit)} h (spec 11-2 sec. 6), not {cap_h}")
    rid = run_id(role, job_id)
    work_dir = Path(work_dir)
    env = dict(env or {})
    check_env(role, env, work_dir, rid, project)
    spec = ROLE_TABLE[role]
    want_cublas = CUBLAS if spec["mode"] == "det" else None
    if cublas != want_cublas:
        raise LedgerError(f"{role}: CUBLAS_WORKSPACE_CONFIG is {cublas!r}, {want_cublas!r} expected")
    precheck_ok, lines, parent = True, [], None
    if role == "det-copy":
        # The det job's precheck ran before det-orig; det-copy starts only after its det-orig is complete.
        orig = [r for r in valid(ledger_dir) if r["role_name"] == "det-orig" and r["job_id"] == str(job_id)]
        if [r["status"] for r in orig] != ["complete"]:
            raise LedgerError(f"det-copy of job {job_id} starts after its det-orig is complete, not "
                              f"{[r['status'] for r in orig]}")
        if orig[0].get("code_sha256") != code_files():
            raise LedgerError(f"the code differs from det-orig of job {job_id}")
        lines = [f"det-orig of job {job_id} complete, code sha256 the same"]
    elif role == "recheck":
        try:
            lines = precheck(ledger_dir, unit, retry_of, diagnostic)
            parent, _ = parent_checked(ledger_dir)
        except LedgerError as e:  # the recheck's ledger records why it computed nothing (sec. 10)
            precheck_ok, lines = False, [str(e)]
            parent = latest(ledger_dir, "det-copy")
    else:
        lines = precheck(ledger_dir, unit, retry_of, diagnostic)
    retry_run = None
    if retry_of:
        earlier = [r for r in load_all(ledger_dir) if r["job_id"] == str(retry_of) and r["role_name"] == role]
        retry_run = earlier[0]["run_id"] if earlier else None
    digest = code_digest()
    manifest_sha = sha256_file(manifest)
    data_dir = work_dir / "data" / "fineweb10B"
    saves = save_steps(role)
    is_det = spec["mode"] == "det" and role != "recheck"
    sweep = sweep_config(env)
    setting = spec["setting"]
    row = HP.hparams(setting, B)._asdict() if setting else None
    if role == "recheck":
        planned = len(RECHECK_STEPS) * (PROBE_SEQ_TOKENS + B)
    elif is_det:
        planned = PROBE_STOP * B
    else:
        planned = K * B
    rec = dict(
        run_id=rid, protocol_revision=commit, role=spec["ledger_role"], method=spec["method"], horizon_ot=f"sweep_K{K}",
        global_sequences=B // 1024, tokens_per_update=B, seed_role=spec["seed_role"],
        seed=f"probe:{PROBE_SEED}" if is_det else ("none" if role == "recheck" else "torch_default"),
        model_parameters=MODEL_PARAMETERS, planned_tokens=planned, gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=estimated_gpu_hours(role), hard_gpu_hour_cap=cap_h, data_manifest_hash=manifest_sha,
        optimizer_config_hash=digest, lr_schedule_hash=digest, experiment=EXPERIMENT,
        todo=TODO, stage=STAGE, role_name=role, check=role, mode=spec["mode"], job_unit=unit, job_name=job_name(unit),
        setting=setting, hparams_row=row, muonh_config=muonh_config(env), sweep_config=sweep, env=env,
        cublas_workspace_config=cublas, batch_tokens=B, train_steps=K,
        save_steps=list(saves) or None, save_dir=env.get("SWEEP_SAVE_DIR"), saves=None,
        code_file=spec["code"], code_sha256=code_files(), recorded_sha256=recorded_files(),
        manifest_sha256=manifest_sha,
        data_manifest_path=str(manifest),
        reserved_shards=reserved_shards(data_dir),
        job_id=str(job_id), retry_of=retry_run, retry_of_job=str(retry_of) if retry_of else None,
        diagnostic=bool(diagnostic), precheck_ok=precheck_ok, precheck_lines=lines,
        status="running", status_note=None, status_detail=None, host=host, hostname=host, cap_h=cap_h,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver, software=versions, pip_freeze_path=str(pip_freeze),
        pip_freeze_sha256=sha256_file(pip_freeze), work_dir=str(work_dir),
        sweep_out=str(work_dir / "sweep") if sweep is not None else None,
        probe_out=str(work_dir / "probe") if is_det else None,
        probe_steps=list(PROBE_STEPS) if is_det else None, probe_stop_step=PROBE_STOP if is_det else None,
        torchinductor_cache_dir=inductor_cache, triton_cache_dir=triton_cache,
        start_time=now_text(), start_epoch=time.time(), end_time=None, elapsed_s=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, torchrun_exit_code=None,
        stopped_cap=None, stopped_by_hand=None, final_step=None, final_val_loss=None, final_val_loss_full=None,
        final_train_time_s=None, n_val_points=None, trials_in_log=None, consumed_tokens=None,
        consumed_tokens_lower_bound=None, discarded_tokens=None,
        probe_saved=None, probe_stopped_at=None, backend=None, hparams=None, hparams_match=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        **{k: None for k in RESULT_FIELDS},
        closed_sha256=None, closed_path=None, closed_members=None,
        wandb_run_name=rid, wandb_group=GROUP_S0, wandb_status="not_attempted", wandb_url=None,
    )
    if role == "recheck":
        lines_of = {s.get("step"): s for s in (parent or {}).get("saves") or []}
        rec.update(
            parent=None if parent is None else dict(run_id=parent["run_id"], job_id=parent["job_id"],
                                                    status=parent.get("status"),
                                                    compare_verdict=parent.get("compare_verdict"),
                                                    blind_gate_ok=parent.get("blind_gate_ok")),
            steps=list(RECHECK_STEPS),
            parent_checkpoint=[(lines_of.get(s) or {}).get("path") for s in RECHECK_STEPS],
            ckpt_sha256={str(s): (lines_of.get(s) or {}).get("sha256") for s in RECHECK_STEPS},
            results_dir=str(work_dir / "recheck"), recheck_exit_code=None, recheck_verdict=None, recheck_path=None,
            recheck_summary=None, recheck_stop_kind=None)
    check_required(rec)
    return rec


def start(ledger_dir, rec):
    path = Path(ledger_dir) / f"{rec['run_id']}.json"
    if path.exists():
        raise LedgerError(f"{path} exists; nothing is written")
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, rec, create=True)
    return path


# ----------------------------------------------------------------------------- finish

def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, TypeError, ValueError):
        return None


def map_status(rec, by_hand):
    """finish_path's statuses as sec. 6's: diverged -> failed, stopped_cap -> stopped; by hand, stopped."""
    detail = rec["status"]
    status = {"stopped_cap": "stopped", "diverged": "failed"}.get(detail, detail)
    if by_hand and status != "complete":
        status = "stopped"
        rec["status_note"] = BY_HAND + (f"; {rec['status_note']}" if rec.get("status_note") else "")
    rec.update(status=status, status_detail=detail, stopped_by_hand=bool(by_hand))


def hparams_values(rec):
    """hparams.json of the copy (no estimate in it) and whether its setting and row are the table's."""
    used = read_json(Path(rec["sweep_out"]) / "hparams.json") if rec.get("sweep_out") else None
    if not isinstance(used, dict):
        rec.update(hparams=None, hparams_match=None)
        return
    keep = ("setting", "batch_tokens", "row", "groups", "table_sha256", "cbs_sha256", "muonh_config")
    rec["hparams"] = {k: used.get(k) for k in keep}
    rec["hparams_match"] = (used.get("setting") == rec["setting"] and used.get("batch_tokens") == B
                            and used.get("row") == rec["hparams_row"])


def consumed_tokens(rec):
    """Revision 2 item 8: (consumed_tokens, consumed_tokens_lower_bound). The first is K x B for a complete training
    run, probe_stopped_at x B for a det run (track3_probe.py stopped it there), None otherwise; the second is the last
    eval step of the Track 3 log x B, for every run."""
    def times_b(step):
        return step * rec["batch_tokens"] if isinstance(step, int) and not isinstance(step, bool) else None
    if rec.get("probe_out"):
        consumed = times_b(rec.get("probe_stopped_at"))
    else:
        consumed = rec["train_steps"] * rec["batch_tokens"] if rec["status"] == "complete" else None
    return consumed, times_b(rec.get("final_step"))


def finish_run(path, torchrun_exit, stopped_cap=False, by_hand=False):
    """A training or det run (finish_path of track3_sweep_ledger, statuses mapped); returns (run_id, status)."""

    def more(rec):
        map_status(rec, by_hand)
        rec["stopped_cap"] = bool(stopped_cap)
        if rec.get("sweep_out"):
            summary = read_json(Path(rec["sweep_out"]) / "summary.json") or {}
            plan = summary.get("shard_plan") or {}
            rec.update(final_val_loss_full=summary.get("final_val_loss"), discarded_tokens=plan.get("discarded_tokens"))
            hparams_values(rec)
        if rec.get("probe_out"):
            meta = read_json(Path(rec["probe_out"]) / "probe_meta.json") or {}
            rec.update(backend=meta.get("backend"), probe_seed=meta.get("seed"),
                       probe_target_sha256=meta.get("target_sha256"))
        rec["consumed_tokens"], rec["consumed_tokens_lower_bound"] = consumed_tokens(rec)
        bad = closed_keys(rec)
        if bad:
            raise LedgerError(f"{rec['run_id']}: closed fields {bad} (spec 11-2 sec. 5.2); nothing is written")

    rid, _ = SL.finish_path(path, torchrun_exit, stopped_cap or by_hand, more=more)
    return rid, read_ledger(path)["status"]


def finish_recheck(path, recheck_exit, stopped_cap=False, by_hand=False):
    """The recheck from its own output (sec. 6): complete (recomputed and compared, recheck_verdict pass or fail),
    stopped (the precheck, an input, the time limit or by hand) or failed (an exception)."""
    rec = read_ledger(path)
    out = read_json(Path(rec["results_dir"]) / "recheck.json")
    out = out if isinstance(out, dict) else None
    verdict = out.get("verdict") if out else None
    if not rec.get("precheck_ok"):
        status, note = "stopped", f"precheck: {'; '.join(rec.get('precheck_lines') or [])}"
    elif by_hand:
        status, note = "stopped", BY_HAND
    elif stopped_cap:
        status, note = "stopped", "stopped by the time limit"
    elif recheck_exit in (0, 1) and verdict in VERDICTS:
        status, note = "complete", None
    elif recheck_exit == 2:
        out = out or {}
        status, note = "stopped", f"{out.get('stop_kind') or 'input'}: {out.get('stop') or 'recheck exit 2'}"
    else:
        status, note = "failed", f"recheck exit {recheck_exit}" + ("" if out else ", no recheck.json")
    closed = (out or {}).get("closed_recheck") or {}
    summary = (out or {}).get("summary")
    summary = {k: summary.get(k) for k in RECHECK_SUMMARY} if isinstance(summary, dict) else None
    mem_max, mem_samples, mem_note = SL.gpu_memory(Path(rec["work_dir"]))
    rec.update(status=status, status_note=note, status_detail=status, end_time=now_text(),
               elapsed_s=time.time() - rec["start_epoch"], recheck_exit_code=recheck_exit,
               stopped_cap=bool(stopped_cap),
               stopped_by_hand=bool(by_hand), recheck_verdict=verdict if status == "complete" else None,
               recheck_path=str(Path(rec["results_dir"]) / "recheck.json") if out else None,
               recheck_summary=summary, recheck_stop_kind=(out or {}).get("stop_kind"),
               closed_sha256=closed.get("sha256"),
               closed_path=closed.get("path"), gpu_memory_used_max_mib=mem_max, gpu_memory_samples=mem_samples,
               gpu_memory_note=mem_note)
    check_required(rec)
    write(path, rec)
    return rec["run_id"], status


def finish(ledger_dir, rid, torchrun_exit=None, stopped_cap=False, by_hand=False, recheck_exit=None):
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rid} has status {rec['status']}, not running; it is not changed")
    if rec["role_name"] == "recheck":
        return finish_recheck(path, recheck_exit, stopped_cap, by_hand)
    if torchrun_exit is None and not by_hand:
        raise LedgerError("--torchrun-exit is required (it may be left out only with --stopped)")
    return finish_run(path, torchrun_exit, stopped_cap, by_hand)


# ----------------------------------------------------------------------------- after finish: results, closing, notes

def record(ledger_dir, rid, **fields):
    """The results of sec. 7.1, 5.1 and the comparison, and the working tree at the end, each written once. With
    blind_path and no blind_gate_ok, blind_gate_ok is read from that output: its gate_ok, false if it cannot be read
    (revision 1 item 3)."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    given = {k: v for k, v in fields.items() if v is not None}
    if "blind_path" in given and "blind_gate_ok" not in given:
        out = read_json(given["blind_path"])
        given["blind_gate_ok"] = isinstance(out, dict) and out.get("gate_ok") is True
        if "blind_expect_steps" in given and (not isinstance(out, dict)
                                              or out.get("expect_steps") != given["blind_expect_steps"]):
            raise LedgerError(f"{given['blind_path']} was run with --expect-steps "
                              f"{out.get('expect_steps') if isinstance(out, dict) else None}, not "
                              f"{given['blind_expect_steps']}; nothing is written")
    if "blind_gate_ok" in given and not isinstance(given["blind_gate_ok"], bool):
        raise LedgerError(f"blind_gate_ok must be true or false, not {given['blind_gate_ok']!r}")
    unknown = sorted(set(given) - set(RESULT_FIELDS))
    if unknown:
        raise LedgerError(f"record takes {RESULT_FIELDS}, not {unknown}")
    if "compare_verdict" in given and given["compare_verdict"] not in VERDICTS:
        raise LedgerError(f"compare_verdict must be one of {VERDICTS}, not {given['compare_verdict']!r}")
    done = sorted(k for k in given if rec.get(k) is not None)
    if done:
        raise LedgerError(f"{rid}: {done} are written already; nothing is changed")
    rec.update(given)
    write(path, rec)
    return {k: rec[k] for k in given}


def close(ledger_dir, rid):
    """Sec. 5.2: <run dir>/closed.tgz holds the cbs_*.jsonl records and metrics.jsonl (the files are kept); its
    SHA-256 goes to closed_sha256. Returns the record's closed fields."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    if rec.get("closed_sha256"):
        raise LedgerError(f"{rid} is closed already ({rec['closed_path']})")
    if not rec.get("sweep_out"):
        raise LedgerError(f"{rid} ({rec['role_name']}) has no records to close")
    sweep = Path(rec["sweep_out"])
    files = [sweep / n for n in CLOSED_FILES if (sweep / n).is_file()]
    if not files:
        raise LedgerError(f"none of {CLOSED_FILES} is in {sweep}")
    out = Path(rec["work_dir"]) / "closed.tgz"
    with tarfile.open(out, "x:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"{sweep.name}/{f.name}")
    rec.update(closed_path=str(out), closed_sha256=sha256_file(out),
               closed_members=[dict(name=f"{sweep.name}/{f.name}", bytes=f.stat().st_size, sha256=sha256_file(f))
                               for f in files])
    write(path, rec)
    return dict(closed_path=rec["closed_path"], closed_sha256=rec["closed_sha256"])


def add_note(ledger_dir, rid, text):
    if not text or not text.strip():
        raise LedgerError("--text must say what is noted")
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    rec["status_note"] = text if not rec.get("status_note") else f"{rec['status_note']}; {text}"
    write(path, rec)
    return rec["status_note"]


def invalidate(ledger_dir, rid, reason):
    """Mark one ledger invalid (nothing else changes, no file is removed), then tag its W&B run invalid. A ledger
    still running is refused: a run stopped by scancel is closed with finish --stopped first (sec. 6)."""
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the run cannot be used")
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is running; close it first: finish --run-id {rid} --stopped")
    if "invalid" in rec:
        raise LedgerError(f"{rid} is marked already; nothing is written")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        raise LedgerError(f"{tmp} exists; nothing is written")
    rec.update(invalid=True, invalid_reason=reason, invalidated_at=now_text())
    # as track3_sweep_ledger.invalidate: the record as read plus three keys (write_ledger would recompute
    # nonfinite_fields from values that are null already)
    with open(tmp, "x") as f:
        f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"invalid: {path}")
    return path, SL.add_wandb_tag([rid])


# ----------------------------------------------------------------------------- command line

def optional_int(text):
    return None if text in (None, "") else int(text)


def yes_no(text):
    if text in (None, ""):
        return None
    if text not in ("yes", "no"):
        raise LedgerError(f"yes or no expected, not {text!r}")
    return text == "yes"


def steps_list(text):
    if text in (None, ""):
        return None
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", text):
        raise LedgerError(f"comma-separated steps expected, not {text!r}")
    return [int(x) for x in text.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run-id")
    p.add_argument("--role", required=True)
    p.add_argument("--job-id", required=True)
    p = sub.add_parser("cap-h")
    p.add_argument("--unit", required=True)
    p = sub.add_parser("save-steps")
    p.add_argument("--role", required=True)
    p = sub.add_parser("precheck")
    p.add_argument("--unit", required=True)
    p.add_argument("--retry-of", default="")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--no-parent", action="store_true")
    p.add_argument("--ledger-dir", required=True)
    st = sub.add_parser("start")
    for name in ("--role", "--job-id", "--ledger-dir", "--work-dir", "--commit", "--gpu-model", "--manifest",
                 "--versions", "--pip-freeze", "--host"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    for name in ("--retry-of", "--gpu-memory", "--gpu-driver", "--project", "--inductor-cache-dir",
                 "--triton-cache-dir"):
        st.add_argument(name, default="")
    st.add_argument("--diagnostic", action="store_true")
    st.add_argument("--env", action="append", default=[])
    fi = sub.add_parser("finish")
    fi.add_argument("--run-id", required=True)
    fi.add_argument("--ledger-dir", required=True)
    fi.add_argument("--torchrun-exit", default="")
    fi.add_argument("--recheck-exit", default="")
    fi.add_argument("--stopped-cap", action="store_true")
    fi.add_argument("--stopped", action="store_true")
    re_ = sub.add_parser("record")
    re_.add_argument("--run-id", required=True)
    re_.add_argument("--ledger-dir", required=True)
    for name in ("--check-exit", "--check-path", "--blind-exit", "--blind-path", "--blind-expect-steps",
                 "--compare-verdict", "--compare-path", "--tree-clean-at-end"):
        re_.add_argument(name, default="")
    for name in ("close", "latest", "add-note"):
        p = sub.add_parser(name)
        p.add_argument("--ledger-dir", required=True)
        if name == "latest":
            p.add_argument("--role", required=True)
        else:
            p.add_argument("--run-id", required=True)
        if name == "add-note":
            p.add_argument("--text", required=True)
    inv = sub.add_parser("invalidate")
    inv.add_argument("run_id")
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run-id":
            print(run_id(args.role, args.job_id))
        elif args.cmd == "cap-h":
            print(cap_hours(args.unit))
        elif args.cmd == "save-steps":
            print(",".join(map(str, save_steps(args.role))))
        elif args.cmd == "precheck":
            if args.no_parent and args.unit != "recheck":
                raise LedgerError("--no-parent goes only with --unit recheck")
            print("\n".join(precheck(args.ledger_dir, args.unit, args.retry_of or None, args.diagnostic,
                                      parent=not args.no_parent)))
        elif args.cmd == "start":
            import os
            rec = start_record(args.ledger_dir, args.role, args.job_id, args.commit, args.gpu_model, args.cap_h,
                               args.manifest, parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host,
                               env=parse_env(args.env), retry_of=args.retry_of or None, diagnostic=args.diagnostic,
                               gpu_memory_total=args.gpu_memory or None, gpu_driver=args.gpu_driver or None,
                               project=args.project or None, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                               inductor_cache=args.inductor_cache_dir or None,
                               triton_cache=args.triton_cache_dir or None)
            path = start(args.ledger_dir, rec)
            print(f"ledger {path}")
            for line in rec["precheck_lines"]:
                print(f"  {line}")
            if not rec["precheck_ok"]:
                print("precheck failed: nothing is computed; finish the ledger as stopped")
                return 3
        elif args.cmd == "finish":
            rid, status = finish(args.ledger_dir, args.run_id, optional_int(args.torchrun_exit), args.stopped_cap,
                                 args.stopped, optional_int(args.recheck_exit))
            print(f"run {rid} {status}")
        elif args.cmd == "record":
            got = record(args.ledger_dir, args.run_id, check_exit=optional_int(args.check_exit),
                         check_path=args.check_path or None, blind_exit=optional_int(args.blind_exit),
                         blind_path=args.blind_path or None, blind_expect_steps=steps_list(args.blind_expect_steps),
                         compare_verdict=args.compare_verdict or None, compare_path=args.compare_path or None,
                         tree_clean_at_end=yes_no(args.tree_clean_at_end))
            print(f"recorded {args.run_id}: {json.dumps(got, sort_keys=True)}")
        elif args.cmd == "close":
            got = close(args.ledger_dir, args.run_id)
            print(f"closed {args.run_id}: {got['closed_path']} sha256 {got['closed_sha256']}")
        elif args.cmd == "latest":
            rec = latest(args.ledger_dir, args.role)
            if rec is None:
                print(f"no {args.role} ledger (neither invalid nor diagnostic) in {args.ledger_dir}")
                return 2
            print(f"{rec['job_id']} {rec['run_id']} {rec['status']}")
        elif args.cmd == "add-note":
            print(f"status_note: {add_note(args.ledger_dir, args.run_id, args.text)}")
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.run_id, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
