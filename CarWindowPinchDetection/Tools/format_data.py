"""Split synthetic recording CSVs into Imagimob-style data.data and force.data files.

For each recording CSV, two files are written into the same folder:
  data.data   Time(Seconds),Current(A),ClosingVoltage(V)
  force.data  Time(Seconds),force(N)

ClosingVoltage follows the dataset convention -(bridge_P - bridge_N).

Usage:
  python .\\Tools\\format_data.py                  # process every CSV under .\\Data
  python .\\Tools\\format_data.py PATH [PATH ...]  # folders (searched recursively) or CSV files
"""

import argparse
import csv
import math
import os
import sys
from collections.abc import Iterable
from pathlib import Path
import tempfile
from typing import Literal

DATA_FILENAME = "data.data"
FORCE_FILENAME = "force.data"

DATA_HEADER = "Time(Seconds),Current(A),ClosingVoltage(V)\n"
FORCE_HEADER = "Time(Seconds),force(N)\n"

# Accepted source header names for each required column.
COLUMN_ALIASES = {
    "time": ("time_s", "time"),
    "current": ("current_A", "current(A)"),
    "force": ("force_N", "force(N)"),
    "bridge_p": ("bridge_P_V", "bridge P(V)"),
    "bridge_n": ("bridge_N_V", "bridge N(V)"),
}


def resolve_columns(header):
    """Map required signals to CSV column indices using the accepted aliases."""
    names = [h.strip() for h in header]
    indices = {}
    for key, aliases in COLUMN_ALIASES.items():
        match = next((names.index(a) for a in aliases if a in names), None)
        if match is None:
            raise ValueError(f"missing column for '{key}' (expected one of {aliases}); header: {names}")
        indices[key] = match
    return indices


def fmt(value, precision=6):
    # Adding 0.0 turns -0.0 into 0.0 so it is not written as "-0.000000e+00".
    return f"{value + 0.0:.{precision}e}"


# Time needs more significant digits than the signals: with 6 decimals in the
# mantissa, 100.00005 and 100.0001 would both become 1.000001e+02.
TIME_PRECISION = 9


def write_tracks(
    folder: Path,
    samples: Iterable[tuple[float, float, float, float]],
    *,
    mode: Literal["w", "x"],
) -> int:
    """Write synchronized Studio tracks and return the number of samples written.

    Each sample is (time in seconds, current in amps, force in newtons,
    closing voltage in volts). Use mode "x" to require new files or "w" to
    overwrite them. Check timestamp order after formatting, since rounding
    could otherwise collapse two samples onto the same timestamp.
    """
    rows = 0
    with (folder / DATA_FILENAME).open(mode, newline="") as data_out, \
            (folder / FORCE_FILENAME).open(mode, newline="") as force_out:
        data_out.write(DATA_HEADER)
        force_out.write(FORCE_HEADER)
        prev_t = None
        for time, current, force, closing_voltage in samples:
            if not all(math.isfinite(value) for value in (time, current, force, closing_voltage)):
                raise ValueError(f"non-finite sample value at data row {rows + 1}")
            t = fmt(time, TIME_PRECISION)
            t_value = float(t)
            if prev_t is not None and t_value <= prev_t:
                raise ValueError(f"timestamp {t} at data row {rows + 1} is not strictly increasing")
            prev_t = t_value
            data_out.write(f"{t},{fmt(current)},{fmt(closing_voltage)}\n")
            force_out.write(f"{t},{fmt(force)}\n")
            rows += 1
    return rows


def format_recording(csv_path):
    """Convert a source CSV to Studio tracks beside it and return the row count.

    Derive closing voltage as bridge N minus bridge P. Write both tracks to
    a temporary folder before replacing any existing outputs, so a conversion
    error leaves the original tracks intact.
    """
    with csv_path.open(newline="") as src:
        reader = csv.reader(src)
        idx = resolve_columns(next(reader))
        i_t, i_c, i_f, i_p, i_n = (idx[k] for k in ("time", "current", "force", "bridge_p", "bridge_n"))
        samples = (
            (float(row[i_t]), float(row[i_c]), float(row[i_f]), float(row[i_n]) - float(row[i_p]))
            for row in reader if row
        )
        with tempfile.TemporaryDirectory(prefix=".format_data-", dir=csv_path.parent) as temp_dir:
            temp_folder = Path(temp_dir)
            rows = write_tracks(temp_folder, samples, mode="x")
            os.replace(temp_folder / DATA_FILENAME, csv_path.parent / DATA_FILENAME)
            os.replace(temp_folder / FORCE_FILENAME, csv_path.parent / FORCE_FILENAME)
            return rows


def collect_csvs(paths):
    """Collect explicit CSV files and recursively search any supplied directories."""
    files = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.csv")))
        elif p.is_file() and p.suffix.lower() == ".csv":
            files.append(p)
        else:
            print(f"Skipping {p}: not a folder or CSV file", file=sys.stderr)
    return files


def main():
    """Convert each selected CSV and return a nonzero status if any conversion fails."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path,
                        default=[Path(__file__).resolve().parents[1] / "Data"],
                        help="Folders (searched recursively) or CSV files. Default: project's Data folder")
    args = parser.parse_args()

    csv_files = collect_csvs(args.paths)
    if not csv_files:
        print("No CSV files found.", file=sys.stderr)
        return 1

    failures = 0
    for csv_path in csv_files:
        try:
            rows = format_recording(csv_path)
            print(f"{csv_path}: {rows} rows -> data.data, force.data")
        except (ValueError, OSError) as exc:
            failures += 1
            print(f"{csv_path}: FAILED ({exc})", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
