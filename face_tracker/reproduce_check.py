"""Re-run rows of the stored benchmark results and compare every field with
the stored CSV (compute_ms, a wall-clock time, is left out).  The settings of
each file (seed, experiment settings, stand-still phase, start on the face)
are read from the first line of its summary file.

    python reproduce_check.py              # 3 rows of every results/benchmark_*.csv
    python reproduce_check.py --rows 20
Writes results/reproduce_check.txt.
"""

import argparse
import csv
import glob
import os
import re
import sys

from benchmark import _one

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"compute_ms"}


def settings(csv_path):
    head = open(csv_path[:-4] + "_summary.txt", encoding="utf-8").readline()
    held = re.search(r"held to >= ([0-9.]+) s", head)
    return (int(re.search(r"seed=(\d+)", head).group(1)), "real-arm experiment" in head,
            float(held.group(1)) if held else 0.0, "pointed at the face" in head)


def check(csv_path, rows=3):
    """Re-run `rows` rows spread over the file; returns (rows checked, [(index, field, stored, new)])."""
    seed, real, min_duration, start_in_view = settings(csv_path)
    stored = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    picked = stored[:: max(1, len(stored) // rows)][:rows]
    differing = []
    for r in picked:
        new = _one((int(r["index"]), seed, r["strategy"], float(r["servo_tau"]), int(r["rate"]), float(r["noise_std"]),
                    float(r["dropout"]), r["perception"], float(r["latency"]), float(r["fps"]), real, min_duration,
                    start_in_view))
        differing += [(r["index"], key, r[key], str(value)) for key, value in new.items()
                      if key not in SKIP and str(value) != r[key]]
    return len(picked), differing


def main(argv=None):
    p = argparse.ArgumentParser(description="re-run stored benchmark rows and compare them field by field")
    p.add_argument("--rows", type=int, default=3, help="rows per file, spread over its cells")
    args = p.parse_args(argv)
    total, bad, lines = 0, 0, []
    for path in sorted(glob.glob(os.path.join(HERE, "results", "benchmark_*seed[0-9]*.csv"))):
        n, differing = check(path, args.rows)
        total, bad = total + n, bad + len(differing)
        lines.append(f"{os.path.basename(path):48s} {n} rows re-run, {len(differing)} differing fields")
        lines += ["   index {}: {} stored {} new {}".format(*d) for d in differing[:5]]
        print(lines[-1], flush=True)
    lines.append(f"{total} rows re-run, {bad} differing fields (compute_ms, a wall-clock time, not compared)")
    print(lines[-1])
    with open(os.path.join(HERE, "results", "reproduce_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
