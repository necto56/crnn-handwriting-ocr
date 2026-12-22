from pathlib import Path
import json, csv, random

root = Path(__file__).resolve().parent


def read(name):
    return [json.loads(s) for s in (root / name).read_text("utf8").splitlines()]


def distance(s, t):
    row = list(range(len(t) + 1))
    for i, c in enumerate(s, 1):
        new = [i]
        for j, d in enumerate(t, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (c != d)))
        row = new
    return row[-1]


def compare(sample, rows, keys):
    refs = [r["ref"] for r in rows]
    n = sum(map(len, refs))
    w = sum(len(t.split()) for t in refs)
    for k in keys:
        err = sum(distance(r["ref"], r[k]) for r in rows)
        we = sum(distance(r["ref"].split(), r[k].split()) for r in rows)
        print(sample, k, n, w, err, we, round(100 * err / n, 2), round(100 * we / w, 2))
        summary.append(
            [sample, k, len(rows), n, w, err, we, 100 * err / n, 100 * we / w]
        )
        if sample == "seed42" and k.startswith("v4_"):
            assert all(
                abs(a - b) < 1e-8 for a, b in zip(summary[-1][-2:], cfg["test"][k[3:]])
            )


summary = []
cfg = json.loads((root / "metrics.json").read_text())
d = read("predictions.jsonl")
assert len(d) == 100 and len(set(r["dataset_idx"] for r in d)) == 100
compare(
    "seed42", d, [k for k in d[0] if k not in ("path", "dataset_idx", "trim", "ref")]
)
compare(
    "untrimmed",
    [r for r in d if not r["trim"]],
    ["v2_lm", "v4_multi", "Daniil-Domino_rgb_4"],
)
if (root / "remaining.jsonl").exists():
    rest = read("remaining.jsonl")
    assert len(rest) == 1444 and {r["dataset_idx"] for r in d + rest} == set(
        range(1544)
    )
    compare("remaining", rest, ["v4", "Daniil_beam4"])
    print("trimmed", sum(r["trim"] for r in rest))
    allrows = rest + [
        dict(r, v4=r["v4_multi"], Daniil_beam4=r["Daniil-Domino_rgb_4"]) for r in d
    ]
    compare("combined", allrows, ["v4", "Daniil_beam4"])
with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "sample",
            "method",
            "lines",
            "chars",
            "words",
            "char_edits",
            "word_edits",
            "cer_pct",
            "wer_pct",
        ]
    )
    writer.writerows(summary)
