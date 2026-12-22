"""Check both disjoint subsets and their union without model dependencies."""

import csv
from pathlib import Path
from math import isclose

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


models = {
    "v4": "v4_multi",
    "Daniil_beam4": "Daniil-Domino_rgb_4",
    "Hukyl_beam4": "Hukyl_rgb_4",
}
summary = {(r["sample"], r["method"]): r for r in read("summary_with_hukyl.csv")}
rows = read("edits.csv")
if sorted(int(r["idx"]) for r in rows) != list(range(1544)):
    raise ValueError("Invalid dataset indices")
for sample, n in [("seed42", 100), ("remaining", 1444), ("combined", 1544)]:
    group = [r for r in rows if sample == "combined" or r["sample"] == sample]
    if len(group) != n:
        raise ValueError(sample)
    for model, alias in models.items():
        expected = summary[sample, alias if sample == "seed42" else model]
        if int(expected["lines"]) != n:
            raise ValueError("Line count")
        for unit, metric in [("char", "cer_pct"), ("word", "wer_pct")]:
            edits = sum(int(r[model + "_" + unit]) for r in group)
            total = sum(int(r[unit + "s"]) for r in group)
            rate = 100 * edits / total
            if (
                edits != int(expected[unit + "_edits"])
                or total != int(expected[unit + "s"])
                or not isclose(rate, float(expected[metric]))
            ):
                raise ValueError((sample, model, metric))
            print(sample, model, metric, round(rate, 2))
