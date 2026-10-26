"""Read a Track 3 log (spec 10-1 sec. 8; exp03 TODO1). Standard library only.

A log is the code (every byte before the first line that starts with "===="), then lines the code printed. The
validation lines are `step:<s>/<T> val_loss:<v> train_time:<t>s step_avg:<a>ms`; one log may hold several trials
(#12 runs num_trials in one process), and each trial starts with its `step:0/` line. Any other line (the header, the
per-step training lines of a console log, "Using seed=...") is ignored. A line that mentions val_loss but has another
form is kept in `malformed` rather than skipped, so a cut-off line cannot hide a value; the one exception is a line
that starts with `tuned_hparams: `, the settings line scripts/track3_sweep36_tuned.py prints before step 0, whose keys
include dang_val_loss (spec 10-5 revision 2): it is skipped.

    python scripts/track3_log.py <log>   prints one line per trial
"""
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SEPARATOR = b"===="
# float() also reads nan, inf and -inf, so a non-finite loss is read, not dropped (spec 10-1 sec. 8)
VAL_LINE = re.compile(r"^step:(\d+)/(\d+) val_loss:(\S+) train_time:(\S+)s step_avg:(\S+)ms$")
# Lines that are never val loss lines although they may contain the word: the exact prefix the code's print0 writes
SKIPPED_PREFIXES = ("tuned_hparams: ",)


class LogError(Exception):
    pass


@dataclass
class Point:
    step: int
    total: int
    val_loss: float
    train_time: float
    step_avg: float
    line: int  # 1-based line number in the log


@dataclass
class Trial:
    points: list = field(default_factory=list)
    malformed: list = field(default_factory=list)  # (line number, text)

    def val(self, step):
        """The val loss logged at step, or None."""
        found = [p.val_loss for p in self.points if p.step == step]
        if len(found) > 1:
            raise LogError(f"step {step} is logged {len(found)} times in one trial")
        return found[0] if found else None

    def last(self):
        return self.points[-1] if self.points else None

    def finite(self):
        return all(math.isfinite(p.val_loss) for p in self.points)


@dataclass
class Log:
    code: bytes
    trials: list


def number(text, line_no):
    try:
        return float(text)
    except ValueError:
        raise LogError(f"line {line_no}: '{text}' is not a number") from None


def parse(data):
    """Log of the bytes of a Track 3 log."""
    lines = data.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith(SEPARATOR):
            break
    else:
        raise LogError("no line starting with ==== (not a Track 3 log)")
    code = b"".join(lines[:i])
    trials = []
    for n, raw in enumerate(lines[i:], start=i + 1):
        text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if text.startswith(SKIPPED_PREFIXES):
            continue
        m = VAL_LINE.match(text)
        if m is None:
            if "val_loss" in text:
                if not trials:
                    raise LogError(f"line {n}: a val_loss line before the first step:0 line")
                trials[-1].malformed.append((n, text))
            continue
        step, total = int(m[1]), int(m[2])
        point = Point(step, total, number(m[3], n), number(m[4], n), number(m[5], n), n)
        if step == 0:
            trials.append(Trial())
        elif not trials:
            raise LogError(f"line {n}: step {step} before the first step:0 line")
        trials[-1].points.append(point)
    return Log(code, trials)


def read(path):
    return parse(Path(path).read_bytes())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python scripts/track3_log.py <log>", file=sys.stderr)
        return 1
    log = read(argv[0])
    for k, t in enumerate(log.trials, start=1):
        last = t.last()
        print(f"trial {k}: {len(t.points)} val lines, last step {last.step}/{last.total} val_loss {last.val_loss} "
              f"train_time {last.train_time}s, finite {t.finite()}, malformed {len(t.malformed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
