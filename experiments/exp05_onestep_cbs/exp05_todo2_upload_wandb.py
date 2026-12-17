"""Uploads the finished trials of exp05 TODO2 to W&B (todo/todo2.md "名前と分担"), after the measurement.

One trial is one W&B run: entity hasegawa01-allegheny-college, project soap-cbs, group exp05-todo2, job_type main, name
and id the run_id. History: one row per condition. Artifact: the ledger, the conditions' records and the numbers of every
set. The centers (centers/) are not sent: the seeds of the random numbers give them again (detail 9). A trial whose ledger
says it was uploaded is not sent again, and an id that W&B already has is refused; only a trial whose own upload failed
half way is resumed. Trials marked invalid are sent too, with that status as a tag. The API key is W&B's own login; nothing
here reads or prints it.
"""
import os
import sys

import exp05_todo1_run as R
import exp05_todo2_run as RUN

ENTITY, PROJECT, GROUP = "hasegawa01-allegheny-college", "soap-cbs", "exp05-todo2"
CONFIG = ("run_id", "experiment", "role", "method", "status", "seed", "seeds", "commit", "draw_base",
          "preregistration_sha256", "code_sha256", "measuring_code", "versions", "machine", "kappa", "beta", "history",
          "settings", "data_sha256", "started_at", "ended_at")
VALUES = ("cbs", "half_width", "spread", "needed", "sets", "middle_batch", "chunk_points", "sets_at_an_end", "ratio",
          "side_a", "side_a_sets", "side_b")


def rows(records):
    """One row per condition, in the order of the plan."""
    out = []
    for rec in records:
        r = dict(step_of_training=rec["step"], condition_status=rec["status"], estimate=rec["estimate"],
                 todo1_cbs=rec["answer"], todo1_ci_low=rec["answer_ci"][0], todo1_ci_high=rec["answer_ci"][1],
                 seconds=rec["seconds"])
        if rec["status"] == "done":
            r.update({k: rec["result"][k] for k in VALUES if rec["result"][k] is not None})
            r.update(ci_low=rec["result"]["ci"][0], ci_high=rec["result"]["ci"][1])
        out.append(r)
    return out


def upload(folder):
    """0 uploaded or already there, 1 failed (written into the ledger)."""
    led = R.read_json(folder / "ledger.json")
    run_id, before = led["run_id"], led["wandb_status"]
    if before == "ok":
        print(f"{run_id}: already uploaded ({led['wandb_url']}); not sent again")
        return 0
    begun = False
    try:
        import wandb
        run = wandb.init(entity=ENTITY, project=PROJECT, group=GROUP, name=run_id, id=run_id, job_type=led["role"],
                         config={k: led[k] for k in CONFIG}, tags=["exp05", "todo2", led["status"]],
                         resume="never" if before is None else "allow")
        begun = True
        led["wandb_status"] = "started"         # from here on W&B holds a run of ours with this id
        R.write_json(folder / "ledger.json", led)
        records = list(RUN.load_conditions(folder).values())
        for i, row in enumerate(rows(records)):
            if i >= run.step:
                run.log(row, step=i)
        stopped = {r["condition"]: r["rule"] for r in records if r["status"] == "stopped"}
        run.summary.update(dict(status=led["status"], failure_reason=led["failure_reason"], conditions=len(records),
                                stopped_by_a_rule=len(stopped), rules=stopped))
        art = wandb.Artifact(f"{run_id}-raw", type="onestep_raw")
        art.add_file(str(folder / "ledger.json"))
        for sub in ("conditions", "sets"):
            if (folder / sub).is_dir():
                art.add_dir(str(folder / sub), name=sub)
        run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - written into the ledger; the measurement is not touched
        led.update(wandb_status="failed" if begun else before, wandb_error=f"{type(e).__name__}: {e}")
        R.write_json(folder / "ledger.json", led)
        print(f"{run_id}: the upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    led.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    R.write_json(folder / "ledger.json", led)
    print(f"{run_id}: uploaded, {url}")
    return 0


def upload_all(place):
    """Sends every trial, once each of the three seeds is measured."""
    unfinished = [s for s in RUN.SEEDS if (t := RUN.latest(place, s)) is None or t[2]["status"] != "complete"]
    if unfinished:
        raise R.Refused(f"`main` is not complete for the seeds {unfinished}; W&B gets the trials after the measurement")
    os.environ.setdefault("WANDB_DIR", str(place.logs))
    return max([upload(folder) for seed in RUN.SEEDS for _, folder, _ in RUN.trials(place, seed)])
