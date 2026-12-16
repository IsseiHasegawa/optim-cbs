"""Uploads the finished trials of exp05 TODO1 to W&B (todo/todo1.md "名前と分担"), after the measurements.

One trial is one W&B run: entity hasegawa01-allegheny-college, project soap-cbs, group exp05-todo1, job_type the role
(check or main), name and id the run_id. History: one row per condition. Artifact: the ledger, the conditions' records
and the raw progress. A trial whose ledger says it was uploaded is not sent again, and an id that W&B already has is
refused; only a trial whose own upload failed half way is resumed. Trials that a rule stopped or that were marked
invalid are sent too, with their status as a tag. The API key is W&B's own login; nothing here reads or prints it.
"""
import os
import sys

import onestep_cbs as O
import exp05_todo1_run as R

ENTITY, PROJECT, GROUP = "hasegawa01-allegheny-college", "soap-cbs", "exp05-todo1"
CONFIG = ("run_id", "experiment", "role", "method", "status", "seed", "seeds", "commit", "draw_base",
          "preregistration_sha256", "code_sha256", "versions", "machine", "history", "draws", "resamples",
          "data_sha256", "started_at", "ended_at")


def rows(records):
    """One row per condition, in the order of the plan."""
    out = []
    for rec in records:
        r, row = rec["result"], dict(step_of_training=rec["step"], beta=rec["beta"], method_name=rec["method"])
        row.update(measured=r["measured"], ci_low=r["ci"][0], ci_high=r["ci"][1], half_width=r["half_width"],
                   kappa=rec["kappa"], loss=rec["loss"], seconds=rec["seconds"], redone=r["redone"])
        for f in O.FORMULAS:
            row[f"estimate_{f}"] = rec["kappa"] * rec["estimates_without_kappa"][f]
            row[f"x_{f}"] = R.x_of(rec, f)
        out.append(row)
    return out


def upload(folder):
    """0 uploaded or already there, 1 failed (written into the ledger)."""
    led = R.read_json(folder / "ledger.json")
    run_id = led["run_id"]
    if led["wandb_status"] == "ok":
        print(f"{run_id}: already uploaded ({led['wandb_url']}); not sent again")
        return 0
    resume = "never" if led["wandb_status"] is None else "allow"
    begun = False
    try:
        import wandb
        run = wandb.init(entity=ENTITY, project=PROJECT, group=GROUP, name=run_id, id=run_id, job_type=led["role"],
                         config={k: led[k] for k in CONFIG}, tags=["exp05", "todo1", led["status"]], resume=resume)
        begun = True
        led["wandb_status"] = "started"         # from here on W&B holds a run of ours with this id
        R.write_json(folder / "ledger.json", led)
        records = R.load_conditions(folder, led["role"])
        for i, row in enumerate(rows(records.values())):
            if i >= run.step:
                run.log(row, step=i)
        run.summary.update(dict(status=led["status"], failure_reason=led["failure_reason"], conditions=len(records),
                                repeats=len(led["repeats"])))
        art = wandb.Artifact(f"{run_id}-raw", type="onestep_raw")
        art.add_file(str(folder / "ledger.json"))
        for sub in ("conditions", "raw"):
            if (folder / sub).is_dir():
                art.add_dir(str(folder / sub), name=sub)
        run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - written into the ledger; the measurement is not touched
        led.update(wandb_status="failed" if begun else led["wandb_status"], wandb_error=f"{type(e).__name__}: {e}")
        R.write_json(folder / "ledger.json", led)
        print(f"{run_id}: the upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    led.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    R.write_json(folder / "ledger.json", led)
    print(f"{run_id}: uploaded, {url}")
    return 0


def upload_all(place):
    found = [t for part in R.PARTS for seed in O.SEEDS for t in R.trials(place, part, seed)]
    if not found:
        raise R.Refused("nothing to upload")
    open_runs = [f.name for _, f, led in found if led["status"] in ("running", "interrupted")]
    if open_runs:
        raise R.Refused(f"not finished yet: {open_runs}; W&B gets the trials after the measurements")
    os.environ.setdefault("WANDB_DIR", str(place.logs))
    return max(upload(folder) for _, folder, _ in found)
