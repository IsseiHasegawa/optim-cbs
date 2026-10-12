"""Fetch kl_opt.py (KL-SOAP) at the pinned commit into third_party/ and verify it (spec 0-6 sec. 3.1).

kl_opt.py has no license grant at the pinned commit, so it is never committed or redistributed (protocol sec. 16 (v));
each machine fetches it with this script. The SHA-256 is checked before anything is written: on a mismatch nothing
is written and the script exits with status 1.

  python scripts/fetch_kl_opt.py               # from GitHub (raw file at the pinned commit)
  python scripts/fetch_kl_opt.py --from-json   # from paper/experiments/results/soap_sources.json, no network

--url, --sha256 and --out exist for the tests (a local fake source); the defaults are the pinned values.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KL_COMMIT = "a02e6221556301cf84f9607c73f327910afb2b95"
KL_URL = f"https://raw.githubusercontent.com/yorkerlin/KL-Methods/{KL_COMMIT}/optim/kl_opt.py"
KL_SHA256 = "442d743e516f7ed453e60d0502460ffdc744b8e1708dbdac56d4aef0929a9c1a"
SOURCES_JSON = REPO / "paper" / "experiments" / "results" / "soap_sources.json"
OUT = REPO / "third_party" / "kl_opt.py"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--from-json", nargs="?", const=str(SOURCES_JSON), default=None, metavar="PATH",
                   help=f"take klsoap.source from this JSON instead of the network (default {SOURCES_JSON})")
    p.add_argument("--url", default=KL_URL)
    p.add_argument("--sha256", default=KL_SHA256)
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args(argv)

    if args.from_json:
        entry = json.loads(Path(args.from_json).read_text())["klsoap"]
        data, source, commit = entry["source"].encode(), args.from_json, entry["commit"]
    else:
        with urllib.request.urlopen(args.url, timeout=60) as response:
            data = response.read()
        source, commit = args.url, KL_COMMIT if args.url == KL_URL else "unknown (not the pinned URL)"
    digest = hashlib.sha256(data).hexdigest()
    if digest != args.sha256:
        print(f"SHA-256 mismatch for {source}: got {digest}, expected {args.sha256}; nothing written",
              file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    print(f"source:  {source}\ncommit:  {commit}\nsha256:  {digest}\nwritten: {out} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
