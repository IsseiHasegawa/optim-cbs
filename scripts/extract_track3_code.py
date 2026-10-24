"""Extract the Track 3 training code of records #12 (MuonW) and #19 (KL-SOAP-H) from their public logs, with the data
script and the license, into third_party/modded_nanogpt/ (spec 10-1 sec. 3; exp03 TODO1).

    python scripts/extract_track3_code.py --repo <clone of KellerJordan/modded-nanogpt at 4ea6b93>

Standard library only. Every file is read with `git show 4ea6b93:<path>`, so the bytes are those of the commit even if
the clone's working tree was touched. A code file is the log from its first byte up to (not including) the first line
that starts with "====": the code prints itself into its log, so it ends with one newline more than the original file.
Nothing is written unless every line count and SHA-256 matches spec 10-1 sec. 1.1, and nothing existing is replaced.
"""
import argparse
import datetime
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "third_party" / "modded_nanogpt"
COMMIT = "4ea6b937337a4889b8cfe3f38a93d120048d8f71"
RESULTS = "records/track_3_optimization/results"
LOG_12 = f"{RESULTS}/1bd8db7a-f3a3-4195-856d-cab7e0816443.txt"
LOGS_19 = [f"{RESULTS}/20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/klsoap-h-b1095_sh090-K3125-seed-{s}.full.txt"
           for s in range(1, 7)]
# (output name, log, lines of code, SHA-256 of those lines): spec 10-1 sec. 1.1
CODES = [
    ("track3_12_muonw.py", LOG_12, 373, "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e"),
    ("track3_19_klsoap_h.py", LOGS_19[0], 487, "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08"),
]
WHOLE = [("cached_fineweb10B.py", "data/cached_fineweb10B.py"), ("LICENSE", "LICENSE")]
SEPARATOR = b"===="


class ExtractError(Exception):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    res = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if res.returncode != 0:
        raise ExtractError(f"git {' '.join(args)} failed: {res.stderr.decode(errors='replace').strip()}")
    return res.stdout


def code_part(log, lines, digest, name):
    """The bytes of log before its first line that starts with ====, checked against the expected line count and
    SHA-256."""
    out = []
    for line in log.splitlines(keepends=True):
        if line.startswith(SEPARATOR):
            break
        out.append(line)
    else:
        raise ExtractError(f"{name}: no line starting with ==== in the log")
    code = b"".join(out)
    if len(out) != lines:
        raise ExtractError(f"{name}: {len(out)} lines before the first ==== line, {lines} expected")
    if sha256(code) != digest:
        raise ExtractError(f"{name}: SHA-256 {sha256(code)}, {digest} expected")
    return code


def collect(repo):
    """{output name: (bytes, source description)}; raises ExtractError before anything is written."""
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if head != COMMIT:
        raise ExtractError(f"{repo}: HEAD is {head}, {COMMIT} expected")
    files = {}
    for name, path, lines, digest in CODES:
        log = git(repo, "show", f"{COMMIT}:{path}")
        files[name] = (code_part(log, lines, digest, name),
                       dict(path=path, lines=f"1-{lines}", log_sha256=sha256(log)))
    # #19: the six seed logs must carry the same code (spec 10-1 sec. 3)
    for path in LOGS_19[1:]:
        log = git(repo, "show", f"{COMMIT}:{path}")
        code_part(log, CODES[1][2], CODES[1][3], f"{CODES[1][0]} ({Path(path).name})")
    for name, path in WHOLE:
        files[name] = (git(repo, "show", f"{COMMIT}:{path}"), dict(path=path, lines="whole file"))
    return files


def source_md(files, when):
    rows = ["# third_party/modded_nanogpt",
            "",
            "Files taken from KellerJordan/modded-nanogpt (MIT, see LICENSE) by scripts/extract_track3_code.py",
            f"(spec 10-1 sec. 3). Commit: `{COMMIT}`. Extracted: {when}.",
            "",
            "Not one character was changed. The two training codes are the leading lines of their logs, up to the",
            "first line that starts with `====`; their last newline comes from the log (the code prints itself into",
            "its log), so each is one newline longer than the original file. #19's code is identical in the logs of",
            "seeds 1-6; it was taken from seed 1.",
            ""]
    for name, (data, src) in files.items():
        rows += [f"## {name}", "",
                 f"- source: `{COMMIT}:{src['path']}`",
                 f"- lines: {src['lines']}"]
        if "log_sha256" in src:
            rows.append(f"- SHA-256 of the whole log: `{src['log_sha256']}`")
        rows += [f"- SHA-256 of this file: `{sha256(data)}` ({len(data)} bytes)", ""]
    return "\n".join(rows)


def sha256sums(files):
    """GNU sha256sum -c format, paths relative to the repository root (the jobs run sha256sum -c from there)."""
    rel = OUT.relative_to(REPO)
    return "".join(f"{sha256(data)}  {rel / name}\n" for name, (data, _) in files.items())


def write(files, out, when):
    if out.exists() and any(out.iterdir()):
        raise ExtractError(f"{out} already has files; nothing is replaced")
    out.mkdir(parents=True, exist_ok=True)
    for name, (data, _) in files.items():
        with open(out / name, "xb") as f:
            f.write(data)
    with open(out / "SOURCE.md", "x") as f:
        f.write(source_md(files, when))
    with open(out / "SHA256SUMS", "x") as f:
        f.write(sha256sums(files))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True, help="local clone of KellerJordan/modded-nanogpt checked out at 4ea6b93")
    args = ap.parse_args(argv)
    try:
        files = collect(Path(args.repo).expanduser())
        write(files, OUT, datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    except ExtractError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    for name, (data, _) in files.items():
        print(f"{sha256(data)}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
