"""Extract the Track 3 training code of records #12 (MuonW) and #19 (KL-SOAP-H) from their public logs, with the data
script and the license, into third_party/modded_nanogpt/ (spec 10-1 sec. 3; exp03 TODO1), and add the code of #36
(spec 10-1 revision 1, R2).

    python scripts/extract_track3_code.py --repo <clone of KellerJordan/modded-nanogpt at 4ea6b93>
    python scripts/extract_track3_code.py --repo <clone> --add-36

--add-36 adds track3_36_muon.py, the repository file records/track_3_optimization/train_gpt_simple.py taken as it is
(not from a log), and appends one line to SHA256SUMS and one section to SOURCE.md; the files already there are not
changed. It writes nothing unless the file has the line count and SHA-256 of revision 1 R1, the same file at 5abb306
(the commit the mentor linked) is byte-identical, and the code part of each of the 10 #36 logs is the file plus one
newline.

--add-37 (spec 11-1 sec. 3) adds track3_37_muonh.py, the repository file of record #37 (MuonH,
records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/train_gpt_simple_muonh_tuned_aux_3250.py) taken as
it is, in the same way: one line appended to SHA256SUMS and one section to SOURCE.md. It writes nothing unless the
file has the line count and SHA-256 of spec 11-1 sec. 1.1, its folder holds exactly the file and 10 .txt logs, and the
code part of each log is the file plus one newline.

    python scripts/extract_track3_code.py --repo <clone> --add-37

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
# #36 (spec 10-1 revision 1, R1): (output name, path, lines, SHA-256); the code part of its logs is the file + "\n"
CODE_36 = ("track3_36_muon.py", "records/track_3_optimization/train_gpt_simple.py", 372,
           "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec")
COMMIT_MENTOR = "5abb30686e5195c3266e25569f754b9c0e71437e"
LOGS_36_DIR = f"{RESULTS}/20260610_tuned_baseline_3250"
N_LOGS_36 = 10
LOG_CODE_36 = (373, "43c45a8957136894c08076c5dff00b4b5537d617d83106dc5189816619a82093")
# #37 (spec 11-1 sec. 1.1): (output name, path, lines, SHA-256); its folder holds the file and N_LOGS_37 logs, whose
# code part is the file + "\n"
CODE_37 = ("track3_37_muonh.py",
           f"{RESULTS}/20260611_muonh_tuned_aux_3250/train_gpt_simple_muonh_tuned_aux_3250.py", 410,
           "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403")
N_LOGS_37 = 10
LOG_CODE_37 = (411, "f612c7c32a219c95c2cf52d3d1d6bb9f063392257c96ed3010481d711c622681")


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


def check_head(repo):
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if head != COMMIT:
        raise ExtractError(f"{repo}: HEAD is {head}, {COMMIT} expected")


def collect(repo):
    """{output name: (bytes, source description)}; raises ExtractError before anything is written."""
    check_head(repo)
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


def log_paths_36(repo):
    """The #36 logs: every entry of their directory, which must be exactly N_LOGS_36 .txt files."""
    names = git(repo, "ls-tree", "--name-only", COMMIT, f"{LOGS_36_DIR}/").decode().splitlines()
    if len(names) != N_LOGS_36 or not all(n.endswith(".txt") for n in names):
        raise ExtractError(f"{LOGS_36_DIR}: {len(names)} entries {names}, {N_LOGS_36} .txt logs expected")
    return sorted(names)


def collect_36(repo):
    """(bytes of track3_36_muon.py, source description); raises ExtractError before anything is written."""
    check_head(repo)
    name, path, lines, digest = CODE_36
    data = git(repo, "show", f"{COMMIT}:{path}")
    if len(data.splitlines(keepends=True)) != lines:
        raise ExtractError(f"{name}: {len(data.splitlines(keepends=True))} lines, {lines} expected")
    if sha256(data) != digest:
        raise ExtractError(f"{name}: SHA-256 {sha256(data)}, {digest} expected")
    if git(repo, "show", f"{COMMIT_MENTOR}:{path}") != data:
        raise ExtractError(f"{name}: {path} differs between {COMMIT_MENTOR} and {COMMIT}")
    logs = []
    for log_path in log_paths_36(repo):
        log = git(repo, "show", f"{COMMIT}:{log_path}")
        # code_part checks the line count and SHA-256 of the log's code; equal to data + newline is what R2 states
        if code_part(log, *LOG_CODE_36, f"{name} ({Path(log_path).name})") != data + b"\n":
            raise ExtractError(f"{name}: the code part of {log_path} is not the file plus one newline")
        logs.append((log_path, sha256(log)))
    return data, dict(path=path, logs=logs)


def source_md_36(data, src, when):
    name = CODE_36[0]
    rows = ["",
            f"## {name}",
            "",
            f"Added by `scripts/extract_track3_code.py --add-36` (spec 10-1 revision 1, R2). Extracted: {when}.",
            "",
            f"- source: `{COMMIT}:{src['path']}`, the repository file itself (not taken from a log)",
            f"- identical to `{COMMIT_MENTOR}:{src['path']}` (the commit the mentor linked)",
            f"- lines: whole file ({CODE_36[2]} lines)",
            f"- SHA-256 of this file: `{sha256(data)}` ({len(data)} bytes)",
            f"- the code part of each of the {len(src['logs'])} #36 logs (lines 1-{LOG_CODE_36[0]}, before the first "
            f"`====` line) has SHA-256 `{LOG_CODE_36[1]}` and equals this file plus one newline (the code prints itself "
            "into its log):"]
    rows += [f"  - `{p}` (SHA-256 of the whole log: `{d}`)" for p, d in src["logs"]]
    return "\n".join(rows) + "\n"


def add_36(data, src, out, when):
    """Write track3_36_muon.py and append to SHA256SUMS and SOURCE.md; nothing already there is changed."""
    name = CODE_36[0]
    sums, source = out / "SHA256SUMS", out / "SOURCE.md"
    missing = [n for n in [n for n, *_ in CODES] + [n for n, _ in WHOLE] + ["SHA256SUMS", "SOURCE.md"]
               if not (out / n).is_file()]
    if missing:
        raise ExtractError(f"{out}: {missing} missing; run the extraction without --add-36 first")
    if (out / name).exists() or name in sums.read_text() or f"## {name}" in source.read_text():
        raise ExtractError(f"{out}: {name} was already added; nothing is replaced")
    for path in (sums, source):
        if not path.read_bytes().endswith(b"\n"):
            raise ExtractError(f"{path} does not end with a newline; nothing is appended")
    with open(out / name, "xb") as f:
        f.write(data)
    with open(sums, "a") as f:
        f.write(f"{sha256(data)}  {OUT.relative_to(REPO) / name}\n")
    with open(source, "a") as f:
        f.write(source_md_36(data, src, when))


def log_paths_37(repo):
    """The #37 logs: the folder of the code must hold exactly the code and N_LOGS_37 .txt files."""
    folder = CODE_37[1].rsplit("/", 1)[0]
    names = git(repo, "ls-tree", "--name-only", COMMIT, f"{folder}/").decode().splitlines()
    logs = sorted(n for n in names if n.endswith(".txt"))
    if len(names) != N_LOGS_37 + 1 or CODE_37[1] not in names or len(logs) != N_LOGS_37:
        raise ExtractError(f"{folder}: {len(names)} entries {names}, the code and {N_LOGS_37} .txt logs expected")
    return logs


def collect_37(repo):
    """(bytes of track3_37_muonh.py, source description); raises ExtractError before anything is written."""
    check_head(repo)
    name, path, lines, digest = CODE_37
    data = git(repo, "show", f"{COMMIT}:{path}")
    if len(data.splitlines(keepends=True)) != lines:
        raise ExtractError(f"{name}: {len(data.splitlines(keepends=True))} lines, {lines} expected")
    if sha256(data) != digest:
        raise ExtractError(f"{name}: SHA-256 {sha256(data)}, {digest} expected")
    logs = []
    for log_path in log_paths_37(repo):
        log = git(repo, "show", f"{COMMIT}:{log_path}")
        if code_part(log, *LOG_CODE_37, f"{name} ({Path(log_path).name})") != data + b"\n":
            raise ExtractError(f"{name}: the code part of {log_path} is not the file plus one newline")
        logs.append((log_path, sha256(log)))
    return data, dict(path=path, logs=logs)


def source_md_37(data, src, when):
    name = CODE_37[0]
    rows = ["",
            f"## {name}",
            "",
            f"Added by `scripts/extract_track3_code.py --add-37` (spec 11-1 sec. 3). Extracted: {when}.",
            "",
            f"- source: `{COMMIT}:{src['path']}`, the repository file itself (not taken from a log)",
            f"- lines: whole file ({CODE_37[2]} lines)",
            f"- SHA-256 of this file: `{sha256(data)}` ({len(data)} bytes)",
            "- not one character was changed",
            f"- the code part of each of the {len(src['logs'])} logs in the same folder (lines 1-{LOG_CODE_37[0]}, "
            f"before the first `====` line) has SHA-256 `{LOG_CODE_37[1]}` and equals this file plus one newline (the "
            "code prints itself into its log):"]
    rows += [f"  - `{p}` (SHA-256 of the whole log: `{d}`)" for p, d in src["logs"]]
    return "\n".join(rows) + "\n"


def add_37(data, src, out, when):
    """Write track3_37_muonh.py and append to SHA256SUMS and SOURCE.md; nothing already there is changed."""
    name = CODE_37[0]
    sums, source = out / "SHA256SUMS", out / "SOURCE.md"
    missing = [n for n in [n for n, *_ in CODES] + [n for n, _ in WHOLE] + [CODE_36[0], "SHA256SUMS", "SOURCE.md"]
               if not (out / n).is_file()]
    if missing:
        raise ExtractError(f"{out}: {missing} missing; run the extraction and --add-36 first")
    if (out / name).exists() or name in sums.read_text() or f"## {name}" in source.read_text():
        raise ExtractError(f"{out}: {name} was already added; nothing is replaced")
    for path in (sums, source):
        if not path.read_bytes().endswith(b"\n"):
            raise ExtractError(f"{path} does not end with a newline; nothing is appended")
    with open(out / name, "xb") as f:
        f.write(data)
    with open(sums, "a") as f:
        f.write(f"{sha256(data)}  {OUT.relative_to(REPO) / name}\n")
    with open(source, "a") as f:
        f.write(source_md_37(data, src, when))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True, help="local clone of KellerJordan/modded-nanogpt checked out at 4ea6b93")
    ap.add_argument("--add-36", action="store_true", help="add the code of #36 to the existing files (revision 1)")
    ap.add_argument("--add-37", action="store_true", help="add the code of #37 to the existing files (spec 11-1)")
    args = ap.parse_args(argv)
    if args.add_36 and args.add_37:
        ap.error("--add-36 and --add-37 are run one at a time")
    when = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        if args.add_37:
            repo = Path(args.repo).expanduser()
            data, src = collect_37(repo)
            add_37(data, src, OUT, when)
            files = {CODE_37[0]: (data, src)}
            print(f"{repo.resolve()}: HEAD {COMMIT}")
            for path, digest in src["logs"]:
                print(f"log checked: {digest}  {path}")
        elif args.add_36:
            data, src = collect_36(Path(args.repo).expanduser())
            add_36(data, src, OUT, when)
            files = {CODE_36[0]: (data, src)}
        else:
            files = collect(Path(args.repo).expanduser())
            write(files, OUT, when)
    except ExtractError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    for name, (data, _) in files.items():
        print(f"{sha256(data)}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
