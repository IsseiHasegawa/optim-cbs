"""Upload exp07 TODO6's records and runs to W&B from Drive (todo/todo6.md, the part 19b request of 2026-12-27, sec. 3).

    python -u todo6_upload_wandb.py [--root <dir>] [--drive <dir>] [--only <kind>]

As todo5_upload_wandb.py and todo4_upload_wandb.py: entity hasegawa01-allegheny-college, project soap-cbs, group
exp07-todo6, on a CPU runtime, and only while no Figure C process runs (a ledger on Drive still running, or a todo6
supervisor of this runtime alive). One W&B run per record, resume="allow", its name and id
exp07-todo6-<kind>-<the record's folder or file name> (a trial: its run_id):
  setup      each setup/<role>_<UTC>/record.json (drivecheck's included); config = the record.
  gpu_kind   each decisions/gpu_kind_<UTC>.json; config = the record.
  gate       each gate/<UTC>/ with a run_record.json; job_type gate; files out/*, run_record.json.
  gputest    each gputest/<UTC>_<t>/ with a run_record.json; job_type gputest; files the test's record.json and
             manifest.json and the outer run_record.json.
  trial      each runs/<run_id>/ whose ledger is closed; job_type adapt or ramp; config = the spec, config.json and the
             ledger (its probe without env names); history by step = train_loss, batch, tokens, lr_mult, matrix_lr,
             adam_beta2 (train_loss.jsonl), the val loss of each version and train_time_s (val.jsonl), and the
             decisions' j, batch_before and batch_after (decisions.jsonl); summary = end.json.
  cap        each cap/cap_<UTC>.json; config = the record.
  trash      each trash/trash_<UTC>.json; config = the record.
  analysis   each analysis/<UTC>/ with a run_record.json; job_type analysis; files out/*, runs.json, run_record.json.
  check      each check/todo6_<UTC>.json; files the .json and the .md; uploaded after the summary (notebook B2's last
             W&B step) and not one of the records of the summary's criterion 5.
--only <kind> uploads only that kind. Each uploaded record gets wandb_status (ok or failed), wandb_url, wandb_error and
wandb_at (exp07_common.iso): in the record (a trial: its ledger), and in this runtime's local copy when there is one;
these four keys are the only change. A record with wandb_status ok is skipped, so nothing is uploaded twice.
WANDB_DIR is /content/wandb (outside the repository); the API key comes from the environment the notebook gives this
process only. The screen shows each record's W&B name and state only: wandb runs silent (WANDB_SILENT, and Settings
quiet, silent and console off), since its own lines at finish() would show the summary's last values; this tool's own
lines go to stdout, which the notebook shows, and stderr goes to a file (the part 19c request of 2026-12-28, sec. 2.1).

Imported unchanged from todo1_upload_wandb.py: ENTITY, PROJECT, MAX_ID, version_key. Copied from todo5_upload_wandb.py
and changed (todo6's records): running, targets, payload, write_back, upload, upload_all, main.
"""
import argparse
import importlib.util
import os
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


U1 = _load("todo1_upload_wandb", "exp07_todo1_upload_tool")
R6 = _load("todo6_run", "exp07_todo6_run_tool")
C = R6.C
ENTITY, PROJECT, MAX_ID = U1.ENTITY, U1.PROJECT, U1.MAX_ID
GROUP = R6.GROUP
PREFIX = R6.PREFIX
KINDS = ("setup", "gpu_kind", "gate", "gputest", "trial", "cap", "trash", "analysis", "check")
W_KEYS = R6.W_KEYS
TRAIN_KEYS = ("train_loss", "batch", "tokens", "lr_mult", "matrix_lr", "adam_beta2")


def TC():
    return R6.TC()


def wandb_module():
    os.environ["WANDB_SILENT"] = "true"  # before the import: wandb reads it when it starts
    import wandb
    return wandb


def wandb_settings(wandb):
    """No wandb line on the screen; a module without Settings fails the upload (recorded), so the real wandb always
    gets it."""
    return wandb.Settings(quiet=True, silent=True, console="off")


def running(t6):
    """Figure C processes that may still run: Drive's ledgers still running and this runtime's supervisors alive."""
    return sorted({rid for rid, _ in R6.running_ledgers(t6)} | set(R6.processes_here()))


def no_w(rec):
    return {k: v for k, v in rec.items() if k not in W_KEYS}


def folders(parent):
    p = Path(parent)
    return sorted((x for x in p.iterdir() if x.is_dir()), key=lambda x: x.name) if p.is_dir() else []


def targets(t6):
    """[(kind, W&B name, record path, local copy or None)] of every record to upload, in the order of KINDS."""
    out = []
    for p in sorted(R6.sub(t6, "setup").glob("*/record.json")) if R6.sub(t6, "setup").is_dir() else []:
        out.append(("setup", f"{PREFIX}setup-{p.parent.name}", p, None))
    for p in R6.kind_decisions(t6):
        out.append(("gpu_kind", f"{PREFIX}gpu_kind-{p.stem}", p, None))
    for kind in ("gate", "gputest"):
        for folder in folders(R6.sub(t6, kind)):
            if (folder / "run_record.json").is_file():
                out.append((kind, f"{PREFIX}{kind}-{folder.name}", folder / "run_record.json", None))
    root = R6.runs_root(t6)
    for p in sorted(root.glob(f"{R6.RUN_PREFIX}*/supervisor/ledger.json")) if root.is_dir() else []:
        rid = p.parent.parent.name
        local = R6.local_ledger(rid)
        out.append(("trial", rid, p, local if local.is_file() else None))
    for kind, pattern in (("cap", "cap_*.json"), ("trash", "trash_*.json")):
        folder = R6.sub(t6, kind)
        for p in sorted(folder.glob(pattern)) if folder.is_dir() else []:
            out.append((kind, f"{PREFIX}{kind}-{p.stem}", p, None))
    for folder in folders(R6.sub(t6, "analysis")):
        if (folder / "run_record.json").is_file():
            out.append(("analysis", f"{PREFIX}analysis-{folder.name}", folder / "run_record.json", None))
    check = R6.sub(t6, "check")
    for p in sorted(check.glob("todo6_*.json")) if check.is_dir() else []:
        out.append(("check", f"{PREFIX}check-{p.stem}", p, None))
    return out


def trial_history(folder):
    """{step: {key: value}} of a trial's train_loss.jsonl, val.jsonl and decisions.jsonl."""
    rows = {}
    for r in C.read_jsonl(folder / "train_loss.jsonl") if (folder / "train_loss.jsonl").is_file() else []:
        rows.setdefault(r["step"], {}).update({k: r.get(k) for k in TRAIN_KEYS})
    for r in C.read_jsonl(folder / "val.jsonl") if (folder / "val.jsonl").is_file() else []:
        h = rows.setdefault(r["step"], {})
        for v, x in (r.get("versions") or {}).items():
            if x is not None:
                h[f"val/{U1.version_key(v)}"] = x["loss"]
        if r.get("train_time_s") is not None:
            h["train_time_s"] = r["train_time_s"]
    for d in C.read_jsonl(folder / "decisions.jsonl") if (folder / "decisions.jsonl").is_file() else []:
        rows.setdefault(d["step"], {}).update(decision_j=d.get("j"), batch_before=d.get("batch_before"),
                                              batch_after=d.get("batch_after"))
    return rows


def trial_payload(t6, rid, led):
    folder = R6.runs_root(t6) / rid
    cfg_doc = R6.read_json_or_none(folder / "config.json") or {}
    first = R6.first_process_of(led)
    spec = R6.read_json_or_none(R6.drive_pdir(t6, first) / "spec.json") if first else None
    led = dict(led)
    led.pop("heartbeats", None)
    probe = dict(led.pop("probe", None) or {})
    probe.pop("env", None)
    cfg = dict(spec=spec, config=cfg_doc, ledger=led, probe=probe)
    hist = trial_history(folder)
    rows = [dict(row, step=step) for step, row in sorted(hist.items())]
    end = R6.read_json_or_none(folder / "end.json") or {}
    return led.get("arm") or "trial", cfg, rows, end, []


def folder_files(folder, extra):
    out = Path(folder) / "out"
    files = []
    if out.is_dir():
        files += [(p, f"out/{p.name}") for p in sorted(out.iterdir()) if p.is_file()]
    files += [(Path(folder) / n, n) for n in extra if (Path(folder) / n).is_file()]
    return files


def payload(t6, kind, path):
    """(job_type, config, history rows, summary, files [(local path, name in the artifact)])."""
    rec = no_w(C.read_json(path))
    folder = Path(path).parent
    if kind in ("setup", "gpu_kind", "cap", "trash"):
        cfg = dict(rec)
        if isinstance(cfg.get("probe"), dict):
            cfg["probe"] = {a: b for a, b in cfg["probe"].items() if a != "env"}
        return kind, cfg, [], dict(status=rec.get("status")), []
    if kind == "gate":
        cfg = {k: rec.get(k) for k in ("folder", "args", "exit_code", "tool_sha256", "versions", "commit", "boot_id",
                                       "runtime_id", "manifest_sha256")}
        return "gate", cfg, [], dict(same=(rec.get("comparison") or {}).get("same")), \
            folder_files(folder, ("run_record.json",))
    if kind == "gputest":
        inner = folder / rec["out"]
        files = [(inner / n, n) for n in ("record.json", "manifest.json") if (inner / n).is_file()]
        files.append((Path(path), "run_record.json"))
        cfg = {k: rec.get(k) for k in ("test", "exit_code", "passed", "gpu_kind", "gpu_name", "commit", "boot_id",
                                       "runtime_id", "record_sha256", "manifest_sha256")}
        return "gputest", cfg, [], dict(passed=rec.get("passed")), files
    if kind == "trial":
        return trial_payload(t6, folder.parent.name, rec)
    if kind == "analysis":
        cfg = {k: rec.get(k) for k in ("folder", "args", "exit_code", "tool_sha256", "versions", "commit", "boot_id",
                                       "runtime_id", "manifest_sha256", "runs_sha256")}
        return "analysis", cfg, [], dict(same=(rec.get("comparison") or {}).get("same")), \
            folder_files(folder, ("runs.json", "run_record.json"))
    md = Path(path).with_suffix(".md")
    files = [(Path(path), Path(path).name)] + ([(md, md.name)] if md.is_file() else [])
    crit = {k: (v or {}).get("passed") for k, v in (rec.get("criteria") or {}).items()}
    return "check", dict(file=Path(path).name, sha256=C.sha256_file(path)), [], \
        dict(all_passed=rec.get("all_passed"), criteria=crit), files


def write_back(path, local, rec):
    """The record with its W&B keys, on Drive and in this runtime's local copy when there is one."""
    text = C.json_text(rec)
    TC().drive_write(path, text)
    if local is not None and Path(local).is_file():
        C.write_checked(local, text)


def upload(t6, kind, name, path, local):
    """Copied from todo5_upload_wandb.upload and changed: 0 uploaded, 1 failed (recorded), 2 skipped."""
    rec = C.read_json(path)
    if rec.get("wandb_status") == "ok":
        print(f"{name}: ok（上げてある。上げ直さない）")
        return 2
    if rec.get("status") == "running":
        print(f"{name}: running（上げない）")
        return 2
    if rec.get("test_mode") and not C.test_mode():
        print(f"{name}: a test record（上げない）")
        return 2
    if len(name) > MAX_ID:
        print(f"{name}: {len(name)} characters, W&B allows {MAX_ID}（上げない）")
        return 2
    try:
        job, cfg, rows, summary, files = payload(t6, kind, path)
        wandb = wandb_module()
        run = wandb.init(entity=ENTITY, project=PROJECT, group=GROUP, name=name, id=name, job_type=job, config=cfg,
                         resume="allow", settings=wandb_settings(wandb))
        done = run.step  # rows before it were uploaded by an earlier attempt
        for row in rows:
            step = row.pop("step")
            if step >= done:
                run.log(row, step=step)
        run.summary.update(summary)
        if files:
            art = wandb.Artifact(f"{name}-files", type=f"todo6_{kind}")
            for local_path, arc in files:
                art.add_file(str(local_path), name=arc)
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - recorded; the record's result is unchanged
        rec.update(wandb_status="failed", wandb_url=None, wandb_error=f"{type(e).__name__}: {e}", wandb_at=C.iso())
        write_back(path, local, rec)
        print(f"{name}: failed（{type(e).__name__}）")
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None, wandb_at=C.iso())
    write_back(path, local, rec)
    print(f"{name}: ok")
    return 0


def upload_all(t6, only=None):
    busy = running(t6)
    if busy:
        print("Figure C processes may still run; nothing is uploaded until none runs")
        return 2
    os.environ["WANDB_DIR"] = str(TC().wandb_dir())
    TC().wandb_dir().mkdir(parents=True, exist_ok=True)
    codes = []
    for kind, name, path, local in targets(t6):
        if only is not None and kind != only:
            continue
        codes.append(upload(t6, kind, name, path, local))
    if only is not None and not codes:
        print(f"{only}: no record of this kind")
        return 2
    return 1 if 1 in codes else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root")
    ap.add_argument("--drive")
    ap.add_argument("--only", choices=KINDS)
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else R6.default_root()
    t6 = Path(args.drive) if args.drive else root / "todo6"
    try:
        TC().require_drive()
        return upload_all(t6, args.only)
    except (C.ToolError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {type(e).__name__}（{e if isinstance(e, C.ToolError) else 'the text is not shown'}）")
        return 1
    except Exception as e:  # noqa: BLE001 - StopAndAsk and the like: the notebook shows no traceback (stderr is a file)
        print(f"ERROR: {type(e).__name__}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
