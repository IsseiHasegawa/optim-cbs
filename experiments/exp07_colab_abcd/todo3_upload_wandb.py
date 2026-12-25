"""Upload exp07 TODO3's runs and records to W&B from Drive, after the runs (todo/todo3.md "記録", 合格基準 6).

    python -u todo3_upload_wandb.py [--drive <dir>] [--only <run_id or record id>]

As todo2_upload_wandb.py (the part 13 request of 2026-12-24, sec. 3.2): one trial is one W&B run, entity
hasegawa01-allegheny-college, project soap-cbs, group exp07-todo3, name and id the run id, job_type the role (target,
statecheck; the records setup, statecheck, drivecheck), resume="allow". A training run: config = its ledger's fields
(the probe without the environment's names) and its config.json; history against the step = every step's training loss
and LR multiplier, and at each val row every version's loss, the row's seconds and train_time_s; summary = end.json. A
record: config = the record. Each run and record gets wandb_status (ok or failed) and wandb_url in its ledger or
record.json; one with wandb_status ok is skipped. Nothing is uploaded while a TODO3 run is running. WANDB_DIR is
/content/wandb (outside the repository); the API key comes from the environment the notebook gives this process only.

The request's sec. 3.2 (stage 2's bug, fixed here only): after a run's W&B fields are written into Drive's ledger, the
same text is written into this runtime's local ledger (<supervisor root>/<run_id>/ledger.json) when there is one, so
that finish-check and watch's copy see the same ledger in both places.

Imported unchanged from todo1_upload_wandb.py: history, config_of, version_key, part_key, MAX_ID, ENTITY, PROJECT.
Copied from todo2_upload_wandb.py with stage 3's group, runs and record roles: running, wandb_init, upload_record,
targets, upload_all, main; and upload_run, changed to write the local ledger too (write_ledger).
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
M = _load("todo3_run", "exp07_todo3_run_tool")
TC, C, I = M.TC, M.C, M.I

ENTITY, PROJECT, MAX_ID = U1.ENTITY, U1.PROJECT, U1.MAX_ID
history, config_of, version_key, part_key = U1.history, U1.config_of, U1.version_key, U1.part_key


def running(drive):
    out = []
    for p in Path(drive).glob(f"{I.PREFIX}*/supervisor/ledger.json"):
        if C.read_json(p).get("status") == "running":
            out.append(p.parent.parent.name)
    return sorted(out)


def wandb_init(**kw):
    import wandb
    return wandb.init(**kw)


def write_ledger(drive, rid, led):
    """Drive's ledger, then this runtime's local ledger with the same text when there is one."""
    text = C.json_text(led)
    TC.drive_write(TC.ledger_path(drive, rid), text)
    local = C.supervisor_root() / rid / "ledger.json"
    if local.exists():
        C.write_checked(local, text)
        print(f"{rid}: the local ledger {local} has the same text")


def upload_run(drive, rid):
    """0 uploaded, 1 failed (recorded), 2 skipped or refused (nothing changed)."""
    path = TC.ledger_path(drive, rid)
    led = C.read_json(path)
    if led.get("wandb_status") == "ok":
        print(f"{rid}: wandb_status ok ({led.get('wandb_url')}); skipped")
        return 2
    if led.get("status") == "running":
        print(f"{rid}: still running; not uploaded", file=sys.stderr)
        return 2
    if led.get("test_mode") and not C.test_mode():
        print(f"{rid}: a test record; not uploaded", file=sys.stderr)
        return 2
    if len(rid) > MAX_ID:
        print(f"{rid}: {len(rid)} characters, W&B allows {MAX_ID}; not uploaded", file=sys.stderr)
        return 2
    folder = Path(drive) / rid
    cfg = C.read_json(folder / "config.json") if (folder / "config.json").exists() else None
    end = C.read_json(folder / "end.json") if (folder / "end.json").exists() else None
    try:
        rows = history(folder)
        run = wandb_init(entity=ENTITY, project=PROJECT, group=I.GROUP, name=rid, id=rid, job_type=led["role"],
                         config=config_of(led, cfg), resume="allow")
        done = run.step
        for step in sorted(rows):
            if step >= done:
                run.log(rows[step], step=step)
        summary = dict(status=led.get("status"), status_note=led.get("status_note"))
        if end is not None:
            summary["end"] = end
        run.summary.update(summary)
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - recorded; the run's result is unchanged
        led.update(wandb_status="failed", wandb_error=f"{type(e).__name__}: {e}")
        write_ledger(drive, rid, led)
        print(f"{rid}: W&B upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    led.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    write_ledger(drive, rid, led)
    print(f"{rid}: uploaded {url}")
    return 0


def upload_record(drive, folder):
    path = Path(folder) / "record.json"
    rec = C.read_json(path)
    rid = rec["record_id"]
    if rec.get("wandb_status") == "ok":
        print(f"{rid}: wandb_status ok ({rec.get('wandb_url')}); skipped")
        return 2
    if rec.get("status") == "running":
        print(f"{rid}: still running; not uploaded", file=sys.stderr)
        return 2
    if rec.get("test_mode") and not C.test_mode():
        print(f"{rid}: a test record; not uploaded", file=sys.stderr)
        return 2
    try:
        cfg = {k: v for k, v in rec.items() if k not in ("wandb_status", "wandb_url", "wandb_error")}
        for k in ("probe",):
            if isinstance(cfg.get(k), dict):
                cfg[k] = {a: b for a, b in cfg[k].items() if a != "env"}
        run = wandb_init(entity=ENTITY, project=PROJECT, group=I.GROUP, name=rid, id=rid, job_type=rec["role"],
                         config=cfg, resume="allow")
        run.summary.update(dict(status=rec.get("status")))
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001
        rec.update(wandb_status="failed", wandb_error=f"{type(e).__name__}: {e}")
        TC.drive_write(path, C.json_text(rec))
        print(f"{rid}: W&B upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    TC.drive_write(path, C.json_text(rec))
    print(f"{rid}: uploaded {url}")
    return 0


def targets(drive):
    """[(kind, id, path)]: every stage-3 training run with a ledger (statecheck's (u) and (r) included), then every
    record of todo3_items.RECORD_ROLES."""
    out = []
    for rid in M.stage3_runs(drive):
        out.append(("run", rid, TC.ledger_path(drive, rid)))
    for role in I.RECORD_ROLES:
        for folder, _ in M.records(drive, role):
            out.append(("record", folder.name, folder))
    return out


def upload_all(drive, only=None):
    busy = running(drive)
    if busy:
        print(f"runs still running {busy}; nothing is uploaded until none runs", file=sys.stderr)
        return 2
    os.environ["WANDB_DIR"] = str(TC.wandb_dir())
    TC.wandb_dir().mkdir(parents=True, exist_ok=True)
    codes = []
    for kind, name, path in targets(drive):
        if only is not None and name != only:
            continue
        codes.append(upload_run(drive, name) if kind == "run" else upload_record(drive, path))
    if only is not None and not codes:
        print(f"{only}: no such run or record", file=sys.stderr)
        return 2
    return 1 if 1 in codes else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    ap.add_argument("--only")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else M.default_drive()
    try:
        TC.require_drive()
        return upload_all(drive, args.only)
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
