"""Upload exp07 TODO1's runs and records to W&B from Drive, after the runs (todo/todo1.md "記録").

    python -u todo1_upload_wandb.py [--drive <dir>] [--only <run_id or record id>]

As exp04's todo5_upload_wandb.py (not changed): one trial is one W&B run, entity hasegawa01-allegheny-college, project
soap-cbs, group exp07-todo1, name and id the run id, job_type the role (gpucheck, timing, resume, mbfit, detprobe; the
records setup, ns5gpu, momtest, esttime, drivecheck), resume="allow". A training run: config = its ledger's fields (the probe without the
environment's names) and its config.json (todo1.md "記録": the line, the batch, LR_ref and the learning rates, the aux
rule, W, the seed, the microbatch, the data order, reserved_files.json's SHA-256, the initial parameters' SHA-256, the
start); history against the step = every step's training loss and LR multiplier, and at each val row every version's
loss (val/m<subset>/<version>; "whole" for the whole val), the row's seconds and train_time_s; summary = end.json. A
record (setup, ns5gpu, momtest, esttime p8 and p32, drivecheck; the part 4 request, sec. 3.6): config = the record. Each run and record gets wandb_status (ok or failed) and
wandb_url in its ledger or record.json; one with wandb_status ok is skipped. Nothing is uploaded while a TODO1 run is
running. WANDB_DIR is /content/wandb (outside the repository); the API key comes from the environment the notebook gives
this process only.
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


TC = _load("todo1_common", "exp07_todo1_common")
C, I = TC.C, TC.I

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64  # exp04's: W&B's limit on a run id
RECORD_ROLES = ("setup", "ns5gpu", "momtest", "esttime", "drivecheck")
# the second part of a record's folder name (exp07-todo1-<role>[_<gpu>]_a<k>): the GPU kind, none, or esttime's probe
RECORD_GPUS = dict(setup=I.GPU_KINDS, ns5gpu=(None,), momtest=(None,), esttime=("p8", "p32"), drivecheck=I.GPU_KINDS)


def version_key(name):
    """A version's name as a W&B key: "raw", or "ewa0.99:restore" as "ewa0p99_restore"."""
    return name.replace(".", "p").replace(":", "_")


def part_key(m):
    return "whole" if m == 1 else f"m{m}"


def history(folder):
    """{step: {key: value}} of a run's training losses and val rows."""
    rows = {}
    for r in C.read_jsonl(Path(folder) / "train_loss.jsonl"):
        rows.setdefault(r["step"], {}).update(train_loss=r["train_loss"], lr_mult=r["lr_mult"])
    for r in C.read_jsonl(Path(folder) / "val.jsonl"):
        h = rows.setdefault(r["step"], {})
        part = part_key(r["subset_m"])
        kind = "extra" if "extra" in (r.get("kinds") or []) else "grid"
        for v, x in r["versions"].items():
            if x is not None:
                h[f"val/{part}/{version_key(v)}"] = x["loss"]
        h[f"val_seconds/{part}_{kind}"] = r.get("seconds")
        if r.get("train_time_s") is not None:
            h["train_time_s"] = r["train_time_s"]
    return rows


def config_of(led, cfg):
    led = dict(led)
    probe = dict(led.pop("probe", None) or {})
    probe.pop("env", None)
    led.pop("heartbeats", None)
    return dict(ledger=led, probe=probe, run=cfg or {})


def running(drive):
    out = []
    for p in Path(drive).glob(f"{I.PREFIX}*/supervisor/ledger.json"):
        if C.read_json(p).get("status") == "running":
            out.append(p.parent.parent.name)
    return sorted(out)


def wandb_init(**kw):
    import wandb
    return wandb.init(**kw)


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
        TC.drive_write(path, C.json_text(led))
        print(f"{rid}: W&B upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    led.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    TC.drive_write(path, C.json_text(led))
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
    """[(kind, id, path)]: every training run with a ledger, then every record of RECORD_ROLES."""
    out = []
    for p in sorted(Path(drive).glob(f"{I.PREFIX}*/supervisor/ledger.json")):
        rid = p.parent.parent.name
        if I.parse_run_id(rid) is not None:
            out.append(("run", rid, p))
    for role in RECORD_ROLES:
        for gpu in RECORD_GPUS[role]:
            for f in TC.record_folders(drive, role, gpu):
                out.append(("record", f.name, f))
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
    drive = Path(args.drive) if args.drive else TC.default_drive()
    try:
        TC.require_drive()
        return upload_all(drive, args.only)
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
