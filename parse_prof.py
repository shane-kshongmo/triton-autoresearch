"""
Parse msprof output and report npu_us_per_iter for the attention kernel.

Usage:
    python parse_prof.py <msprof_output_dir>

Appends to stdout in --- format so the agent can grep run.log:
    npu_us_per_iter: 1234.56

msprof output structure (CANN 7.x / 8.x):
    <output_dir>/
      <device_or_timestamp>/
        mindstudio_profiler_output/
          summary/
            op_summary_<id>.csv    ← operator-level timing
"""

import sys
import os
import glob
import csv

# ---------------------------------------------------------------------------
# Constants — must stay in sync with bench.py
# ---------------------------------------------------------------------------

WARMUP_ITERS = 5
BENCH_ITERS  = 20
BENCH_SHAPES = [
    (1,  4096, 2048, 16, 512, 64),
    (2,  4096, 2048, 16, 512, 64),
    (8,  1024, 2048, 16, 512, 64),
    (16, 1024, 2048, 16, 512, 64),
]
# msprof captures warmup + bench, so total per shape = WARMUP_ITERS + BENCH_ITERS
TOTAL_ITERS = len(BENCH_SHAPES) * (WARMUP_ITERS + BENCH_ITERS)

# Kernel name fragment to match in the Op Name column.
# Triton registers the Python function name with CANN.
KERNEL_NAME = "sparse_flash_attention_prefill_kernel_cvpipe"

# Duration column names across CANN versions (tried in order)
DURATION_COLS = [
    "Task Duration(us)",
    "Duration(us)",
    "Total Duration(us)",
    "Execution Time(us)",
    "aicore_time(us)",
]

# Op Name column names across CANN versions
NAME_COLS = ["Op Name", "Name", "Op Type"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_op_summary_csvs(prof_dir: str):
    pattern = os.path.join(prof_dir, "**", "op_summary*.csv")
    csvs = glob.glob(pattern, recursive=True)
    if not csvs:
        # Also try without 'summary' subdirectory
        pattern2 = os.path.join(prof_dir, "**", "*op_stat*.csv")
        csvs = glob.glob(pattern2, recursive=True)
    return csvs


def _detect_columns(fieldnames):
    """Return (name_col, dur_col) or (None, None) if not found."""
    name_col = next((c for c in NAME_COLS if c in fieldnames), None)
    dur_col  = next((c for c in DURATION_COLS if c in fieldnames), None)
    return name_col, dur_col


def _parse_csvs(csv_paths):
    total_us = 0.0
    count    = 0
    skipped  = []

    for path in csv_paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            name_col, dur_col = _detect_columns(fieldnames)

            if dur_col is None:
                skipped.append((path, fieldnames))
                continue

            for row in reader:
                name = row.get(name_col or "", "")
                if KERNEL_NAME not in name:
                    continue
                try:
                    total_us += float(row[dur_col])
                    count    += 1
                except (ValueError, KeyError):
                    pass

    return total_us, count, skipped

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python parse_prof.py <msprof_output_dir>")
        sys.exit(1)

    prof_dir = sys.argv[1]

    if not os.path.isdir(prof_dir):
        print(f"ERROR: directory not found: {prof_dir}")
        sys.exit(1)

    csvs = _find_op_summary_csvs(prof_dir)
    if not csvs:
        print(f"ERROR: no op_summary*.csv found under {prof_dir}")
        print("       Verify msprof ran successfully and --output points to the right directory.")
        sys.exit(1)

    total_us, count, skipped = _parse_csvs(csvs)

    if skipped:
        for path, cols in skipped:
            print(f"WARNING: skipped {os.path.basename(path)} — no known duration column. Columns: {cols}")

    if count == 0:
        print(f"ERROR: kernel '{KERNEL_NAME}' not found in profiling data.")
        print(f"       Searched {len(csvs)} CSV file(s): {[os.path.basename(c) for c in csvs]}")
        print("       The kernel name in msprof may differ — check the CSV manually.")
        sys.exit(1)

    npu_us_per_iter = total_us / TOTAL_ITERS

    print()
    print("---")
    print(f"npu_us_per_iter: {npu_us_per_iter:.2f}"
          f"   ({count} records / {TOTAL_ITERS} expected iters, {total_us:.1f} us total)")


if __name__ == "__main__":
    main()
