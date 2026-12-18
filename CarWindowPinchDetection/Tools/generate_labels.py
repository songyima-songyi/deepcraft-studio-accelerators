"""Generate pinch labels from force.data for a user-specified force range.

Each force cycle that rises through LOW newtons gets at most one `pinch` label.
The label starts at the first LOW crossing and ends where force first reaches
HIGH, or at the cycle's peak force if HIGH is never reached. A cycle rearms
after force falls below the reset force.

The label file is written beside each force.data file. An existing file with
that name is overwritten; otherwise it is created. With no input paths, the
command searches the project's Data directory recursively. Pass a recording
folder to limit the run, and use --label-file to keep separate label variants.

Examples for a newly generated recording:
  python .\\Tools\\generate_labels.py --force-range 60 70 .\\Data\\train\\run_027
  python .\\Tools\\generate_labels.py --force-range 55 70 --label-file label2.label .\\Data\\train\\run_027
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from format_data import FORCE_FILENAME

DEFAULT_LABEL_FILENAME = "label.label"
LABEL_SUFFIX = ".label"
LABEL_CLASS = "pinch"
LABEL_HEADER = "Time(Seconds),Length(Seconds),Label(string),Confidence(double),Comment(string)\n"
TIME_COLUMN = "Time(Seconds)"
FORCE_COLUMN = "force(N)"
DEFAULT_RESET_MARGIN_N = 10.0


def default_reset_force(low: float) -> float:
    """Rearm 10 N below LOW, but never below LOW / 2."""
    return max(low - DEFAULT_RESET_MARGIN_N, low / 2)


def read_force(force_path: Path) -> Iterator[tuple[float, float]]:
    """Stream (time in seconds, force in newtons) from a Studio force track.

    Skip empty rows. Raise ValueError for missing columns, invalid or
    non-finite samples, non-increasing timestamps, or an empty track.
    """
    with force_path.open("r", encoding="utf-8-sig", newline="") as force_file:
        reader = csv.reader(force_file)
        header = [name.strip() for name in next(reader, [])]
        if TIME_COLUMN not in header or FORCE_COLUMN not in header:
            raise ValueError(f"expected columns {TIME_COLUMN!r} and {FORCE_COLUMN!r}; header: {header}")
        i_time, i_force = header.index(TIME_COLUMN), header.index(FORCE_COLUMN)

        previous_time: float | None = None
        for row_number, row in enumerate(reader, start=2):
            if not row:
                continue
            try:
                time, force = float(row[i_time]), float(row[i_force])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"invalid time or force at row {row_number}") from exc
            if not math.isfinite(time) or not math.isfinite(force):
                raise ValueError(f"non-finite time or force at row {row_number}")
            if previous_time is not None and time <= previous_time:
                raise ValueError(f"time must increase strictly at row {row_number}")
            previous_time = time
            yield time, force

        if previous_time is None:
            raise ValueError("no force samples found")


def find_pinches(
    samples: Iterable[tuple[float, float]],
    low: float,
    high: float,
    reset: float,
) -> list[tuple[float, float]]:
    """Return pinch intervals as (start time, duration), both in seconds.

    Read samples in time order and use their timestamps without interpolation.
    The first sample at or above LOW starts a label if it is still below HIGH.
    End the label at the first sample at or above HIGH. If force drops below
    RESET or the recording ends first, use the earliest sample at the cycle's
    maximum force. Skip zero-duration intervals and wait until force falls
    below RESET before considering another LOW crossing. Thresholds are in newtons.
    """
    labels: list[tuple[float, float]] = []
    cycle_armed = True
    pinch_start: float | None = None
    peak_time = 0.0
    peak_force = -math.inf
    previous_force = -math.inf

    def close_at_peak() -> None:
        if pinch_start is not None and peak_time > pinch_start:
            labels.append((pinch_start, peak_time - pinch_start))

    for time, force in samples:
        if force < reset:
            close_at_peak()
            cycle_armed = True
            pinch_start = None
        elif cycle_armed and previous_force < low <= force:
            cycle_armed = False
            # A jump straight to HIGH would give a zero-length label, so it is skipped.
            if force < high:
                pinch_start, peak_time, peak_force = time, time, force
        elif pinch_start is not None:
            if force >= high:
                labels.append((pinch_start, time - pinch_start))
                pinch_start = None
            elif force > peak_force:
                peak_time, peak_force = time, force
        previous_force = force

    close_at_peak()
    return labels


def write_labels(label_path: Path, labels: Iterable[tuple[float, float]]) -> None:
    """Create or overwrite a Studio label track with pinch intervals."""
    with label_path.open("w", encoding="utf-8", newline="") as label_file:
        label_file.write(LABEL_HEADER)
        for start_time, length in labels:
            label_file.write(f"{start_time:.7f},{length:.7f},{LABEL_CLASS},1,\n")


def label_filename(value: str) -> str:
    """Validate a bare label file name, appending .label when it is missing."""
    if not value or value in {".", ".."} or Path(value).name != value:
        raise argparse.ArgumentTypeError(f"'{value}' must be a file name without folders")
    return value if value.lower().endswith(LABEL_SUFFIX) else value + LABEL_SUFFIX


def finite_float(value: str) -> float:
    """Parse a CLI threshold, rejecting NaN and infinities."""
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError(f"'{value}' is not a finite number")
    return number


def collect_force_files(paths: list[Path]) -> list[Path]:
    """Return sorted, unique force track paths from files or recursive folder scans."""
    force_files: set[Path] = set()
    for path in paths:
        if path.is_file() and path.name == FORCE_FILENAME:
            force_files.add(path)
        elif path.is_dir():
            force_files.update(path.rglob(FORCE_FILENAME))
        else:
            print(f"Skipping {path}: not a folder or {FORCE_FILENAME} file", file=sys.stderr)
    return sorted(force_files)


def main() -> int:
    """Generate labels for each input track and report failures without stopping the batch."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path,
                        default=[Path(__file__).resolve().parents[1] / "Data"],
                        help=f"Folders (searched recursively) or {FORCE_FILENAME} files. "
                             "Default: project's Data folder")
    parser.add_argument("--force-range", nargs=2, type=finite_float, required=True, metavar=("LOW", "HIGH"),
                        help="Label from the first LOW crossing (N) until force reaches HIGH (N)")
    parser.add_argument("--label-file", type=label_filename, default=DEFAULT_LABEL_FILENAME,
                        help=f"Label file name written beside each {FORCE_FILENAME}; overwritten if it "
                             f"exists, created otherwise. Default: {DEFAULT_LABEL_FILENAME}")
    parser.add_argument("--reset-force", type=finite_float,
                        help="Force (N) below which a cycle rearms. "
                             f"Default: LOW - {DEFAULT_RESET_MARGIN_N:g}, but not below LOW / 2")
    args = parser.parse_args()

    low, high = args.force_range
    if not 0 < low < high:
        parser.error("--force-range requires 0 < LOW < HIGH")
    reset = default_reset_force(low) if args.reset_force is None else args.reset_force
    if reset >= low:
        parser.error("--reset-force must be below LOW")

    force_files = collect_force_files(args.paths)
    if not force_files:
        print(f"No {FORCE_FILENAME} files found.", file=sys.stderr)
        return 1

    print(f"Labeling {low:g}-{high:g} N (rearm below {reset:g} N) into {args.label_file}")
    failures = 0
    for force_path in force_files:
        label_path = force_path.with_name(args.label_file)
        try:
            labels = find_pinches(read_force(force_path), low, high, reset)
            action = "overwrote" if label_path.exists() else "created"
            write_labels(label_path, labels)
            print(f"{force_path.parent}: {action} {args.label_file} with {len(labels)} labels")
        except (OSError, ValueError, csv.Error) as exc:
            failures += 1
            print(f"{force_path}: FAILED ({exc})", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
