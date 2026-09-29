"""Add tags to the 51 W&B runs that existed in project soap-cbs on 2026-09-29 (before check 2).

Why: the project mixes setup runs, tests, diagnostics and measurements, and an invalid measurement
(pilot-a1-throughput, disk-bound, not used) sits next to the valid one (pilot-a1-throughput-v2).
Tags agreed with the user on 2026-09-29:
  stage tags (one per run): setup, paper-rerun, pilot-6.1, pilot-6.2, ledger
  status tags (only where needed): invalid (do not use), superseded (replaced by a later run),
                                   intended-fail (a run that was made to fail on purpose)
Only tags are added. Existing tags are kept; nothing is removed. Config, summary, history and files are
not meant to change: the script records a hash of each run's config and summary before the update and
checks it again after, and reports any difference.

Run on a Bridges-2 login node (W&B credentials are there), from ~/soap-cbs:
  $PROJECT/envs/soap/bin/python checks/check2_wandb/tag_existing_runs.py              # dry run: prints the plan
  $PROJECT/envs/soap/bin/python checks/check2_wandb/tag_existing_runs.py --apply --only 8oaxrbmb   # one run first
  $PROJECT/envs/soap/bin/python checks/check2_wandb/tag_existing_runs.py --apply      # all runs
The script stops without changing anything if the project's runs are not exactly the 51 runs listed here.
To undo: remove the tags in the W&B UI (runs table -> select runs -> Tags), or with the API.
"""
import argparse
import hashlib
import json
import sys

PROJECT = "hasegawa01-allegheny-college/soap-cbs"

STAGE = {
    "setup": ["h3g10elm", "y9i4l2wc", "tznu3d9z", "xxnsr7vt"],
    "paper-rerun": ["08d1wjkl"],
    "pilot-6.1": ["l5scjdsc", "9p37teu0"],
    "pilot-6.2": [
        # pilot-a1-throughput (9/24 measurement, disk-bound)
        "3oudwbsu", "qq1f92ll", "ubghx711", "caotdmtd", "verg0h3r", "cy2ztsaq", "ea7jgkv6", "i6jb2rmk",
        "gxfiuglr", "mxlvvadl", "opt0htpi", "4v383l9f", "4opjiyy5", "9y82d03c", "4h0i1m60",
        # data-io-test, data-equiv-test, diagnostics
        "qyl7kljy", "4pd9zbxq", "meap0uvy", "g0skf75j", "my6ahgok", "49ck7sez", "3ujlmdok",
        # microbatch-test
        "bw7ff8jv", "gscbaacf", "m68thw11", "iwc5cjzf",
        # pilot-a1-throughput-v2 (the protocol 6.2 measurement)
        "8j9gvxwc", "p9xwujnu", "zfu426dj", "u1yili1s", "72rgh9qs", "z3vbh3l5", "33hf1qr7", "p5yb74bg",
        "q76ndjqe", "4fkka6cg", "zemmwuvp", "qiiv3lmx", "v19gsod8", "oglbrog4", "qg8xj5mi",
        # l40s-check, pilot-a1-summary
        "5q0t0z7w", "6j8mkisv",
    ],
    "ledger": ["8oaxrbmb"],
}
STATUS = {
    "invalid": ["3oudwbsu", "qq1f92ll", "ubghx711", "caotdmtd", "verg0h3r", "cy2ztsaq", "ea7jgkv6", "i6jb2rmk",
                "gxfiuglr", "mxlvvadl", "opt0htpi", "4v383l9f", "4opjiyy5", "9y82d03c", "4h0i1m60"],
    "superseded": ["l5scjdsc"],   # correctness run of 9/24 (warn_only=True); replaced by 9p37teu0 on 9/25
    "intended-fail": ["iwc5cjzf"],  # sigterm_test_adamw_B1024: stopped on purpose by `timeout`
}


def wanted_tags():
    tags = {}
    for table in (STAGE, STATUS):
        for tag, ids in table.items():
            for rid in ids:
                tags.setdefault(rid, set()).add(tag)
    return tags


def fingerprint(run):
    cfg = json.dumps(dict(run.config), sort_keys=True, default=str)
    summ = json.dumps(dict(run.summary._json_dict), sort_keys=True, default=str)
    return hashlib.sha256(cfg.encode()).hexdigest()[:16], hashlib.sha256(summ.encode()).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true", help="write the tags (default: dry run)")
    p.add_argument("--only", nargs="+", help="with --apply: only these run ids")
    args = p.parse_args()

    want = wanted_tags()
    assert sum(len(v) for v in STAGE.values()) == len(want) == 51, "the plan must cover 51 runs, one stage tag each"

    import wandb
    api = wandb.Api()
    runs = {r.id: r for r in api.runs(PROJECT)}
    missing, extra = sorted(set(want) - set(runs)), sorted(set(runs) - set(want))
    if missing or extra:
        print(f"STOP: the project does not match the plan. missing={missing} extra={extra}. Nothing was changed.")
        sys.exit(1)
    if args.only and set(args.only) - set(want):
        print(f"STOP: unknown run ids in --only: {sorted(set(args.only) - set(want))}. Nothing was changed.")
        sys.exit(1)

    todo = [rid for rid in sorted(want, key=lambda i: runs[i].created_at) if not args.only or rid in args.only]
    changed, problems = 0, []
    for rid in todo:
        r = runs[rid]
        before = sorted(r.tags)
        after = sorted(set(r.tags) | want[rid])
        mark = "same" if before == after else "add"
        print(f"{rid}  {r.name:45.45s}  group={str(r.group):24.24s}  {before} -> {after}  [{mark}]")
        fp_before = fingerprint(r)  # also in a dry run, so that a problem reading config/summary shows up early
        if not args.apply or before == after:
            continue
        r.tags = after
        r.update()
        r2 = api.run(f"{PROJECT}/{rid}")
        fp_after = fingerprint(r2)
        if sorted(r2.tags) != after:
            problems.append(f"{rid}: tags after update are {sorted(r2.tags)}")
        if fp_before != fp_after:
            problems.append(f"{rid}: config/summary fingerprint changed {fp_before} -> {fp_after}")
        changed += 1

    print(f"\n{'APPLIED' if args.apply else 'DRY RUN'}: {len(todo)} runs listed, {changed} updated.")
    if problems:
        print("PROBLEMS:")
        for m in problems:
            print("  " + m)
        sys.exit(1)
    if args.apply:
        print("Checked after each update: tags as planned; config and summary fingerprints unchanged.")


if __name__ == "__main__":
    main()
