"""Check of one stream M stage-2 run's records (spec 11-3b sec. 7, todo/todo9.md "段階2：推定量の検証"). Standard
library only.

    python scripts/track3_muonh_s2_check.py <SWEEP_OUT> --ledger <ledger>

The checks of scripts/track3_muonh_check.py (imported, not changed) with the ledger's setting, which may be any that
track3_muonh_hparams.hparams() reads (STAGE2 included): the eval steps, tokens = step x B, finite val losses, the
consumed tokens K x B, one lr line per step with each group's initial_lr x #37's multiplier and that group's cooldown,
the save lines, files and SHA-256, the grad lines' number and fields (never their values), hparams.json's setting and
row equal to hparams(setting, B), and its table_sha256 and cbs_sha256 equal to the ledger's. Besides, summary.json's
batch_tokens, train_steps and save_steps must be the ledger's (none: no save steps).
Prints the result as JSON: pass or fail and the reasons, no val loss, no estimate, no squared gradient norm. Exit 0 if
every check holds, 1 if not.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_check as MC  # noqa: E402


def check(out_dir, ledger):
    try:
        rec = json.loads(Path(ledger).read_text())
        setting = rec["setting"]
        want = dict(batch_tokens=rec["batch_tokens"], train_steps=rec["train_steps"],
                    save_steps=rec.get("save_steps") or [])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return dict(sweep_out=str(out_dir), ledger=str(ledger), verdict="fail",
                    reasons=[f"the ledger cannot be read: {type(e).__name__}"])
    result = MC.check(out_dir, setting, ledger)
    try:
        cfg = json.loads((Path(out_dir) / "summary.json").read_text()).get("config", {})
    except (OSError, ValueError):
        cfg = {}
    got = dict(batch_tokens=cfg.get("batch_tokens"), train_steps=cfg.get("train_steps"),
               save_steps=cfg.get("save_steps") or [])
    differ = sorted(k for k in want if got[k] != want[k])
    reasons = list(result["reasons"])
    if differ:
        reasons.append(f"summary.json's {', '.join(differ)} are not the ledger's")
    return dict(result, ledger_fields=want, ledger_mismatches=differ, verdict="fail" if reasons else "pass",
                reasons=reasons)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    ap.add_argument("--ledger", required=True)
    args = ap.parse_args(argv)
    result = check(args.sweep_out, args.ledger)
    print(json.dumps(result, indent=1, allow_nan=False, default=repr))
    if result["reasons"]:
        print(f"track3_muonh_s2_check: fail: {'; '.join(result['reasons'])}", file=sys.stderr)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
