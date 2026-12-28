"""Recompute the Markdown comparison from per-run medians. Requires Python 3.8+."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.csv")
variants = ("standard", "no-minmax")
cases = defaultdict(dict)

with path.open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        key = (int(row["side"]), row["step"])
        variant, run = row["variant"], int(row["run"])
        rates = float(row["hypernoise_mpx_s"]), float(row["fastnoise2_mpx_s"])
        if variant not in variants or not all(math.isfinite(x) and x > 0 for x in rates):
            raise ValueError(f"Invalid observation: {row}")
        if (variant, run) in cases[key]:
            raise ValueError(f"Duplicate observation: {row}")
        cases[key][variant, run] = rates

if not cases:
    raise ValueError("No observations")
runs = {run for case in cases.values() for _, run in case}
expected = {(variant, run) for variant in variants for run in runs}

print("| Grid | Step | HyperNoise | FN2 | Ratio | HyperNoise¹ | FN2¹ | Ratio¹ |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for (side, step), samples in sorted(cases.items()):
    if samples.keys() != expected:
        raise ValueError(f"Incomplete runs for {side}² at step {step}")
    columns = [f"{side}²", step]
    for variant in variants:
        hn, fn = map(median, zip(*(samples[variant, run] for run in runs)))
        columns.extend((f"{hn:.1f}", f"{fn:.1f}", f"{hn / fn:.2f}×"))
    print("| " + " | ".join(columns) + " |")
