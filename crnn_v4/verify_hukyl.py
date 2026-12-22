import csv, json
from pathlib import Path

root = Path(__file__).resolve().parent


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        col = [i]
        for j, y in enumerate(b, 1):
            col.append(min(row[j] + 1, col[-1] + 1, row[j - 1] + (x != y)))
        row = col
    return row[-1]


def read(name):
    return [json.loads(s) for s in (root / name).read_text("utf8").splitlines()]


old = read("predictions.jsonl")
rest = read("remaining.jsonl")
new = read("hukyl_remaining.jsonl")
assert len(new) == len(rest) == 1444 and len(old) == 100
assert {r["dataset_idx"] for r in old + new} == set(range(1544))
for a, b in zip(rest, new):
    assert all(a[k] == b[k] for k in ("dataset_idx", "path", "ref"))
    assert (
        " ".join(b["raw"].split()).replace("ё", "е").replace("Ё", "Е")
        == b["Hukyl_beam4"]
    )
rows = []
for sample, data in [("remaining", new), ("combined", new + old)]:
    pairs = [
        (r["ref"], r["Hukyl_beam4"] if "Hukyl_beam4" in r else r["Hukyl_rgb_4"])
        for r in data
    ]
    nc = sum(len(t) for t, h in pairs)
    nw = sum(len(t.split()) for t, h in pairs)
    ec = sum(distance(t, h) for t, h in pairs)
    ew = sum(distance(t.split(), h.split()) for t, h in pairs)
    rows.append(
        [sample, "Hukyl_beam4", len(data), nc, nw, ec, ew, 100 * ec / nc, 100 * ew / nw]
    )
    print(rows[-1])
with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
    prev = list(csv.reader(f))
with (root / "summary_with_hukyl.csv").open("w", encoding="utf-8-sig", newline="") as f:
    csv.writer(f).writerows(prev + rows)


def pct(x):
    return f"{x:.2f}".replace(".", ",")


a, b = rows
text = f"""# Дополнение к отчёту. Hukyl/trocr-kgb-archive

На тех же 1 444 строках, которые не входили в исходную сотню, получены следующие результаты. Чем меньше значения CER и WER, тем лучше.

| Система | Символьные правки | CER, % | Словесные правки | WER, % |
|---|---:|---:|---:|---:|
| CRNN v4 | 1 164 | 8,44 | 676 | 33,62 |
| Daniil-Domino Beam 4 | 1 425 | 10,33 | 646 | 32,12 |
| Hukyl Beam 4 | {a[5]} | {pct(a[7])} | {a[6]} | {pct(a[8])} |

Для Hukyl использованы исходные RGB-изображения и штатный TrOCRProcessor. На RTX 5060 Ti обработаны пакеты по 16 строк, последний пакет содержит 4 строки. Beam Search ширины 4, до 64 новых токенов, ранняя остановка и кэш включены, сэмплирование отключено, length_penalty=1, no_repeat_ngram_size=0. Повторные пробелы свёрнуты, ё заменена на е с сохранением регистра. Знаменатели составляют {a[3]} символов и {a[4]} слов. Правки считаются отдельно для каждой строки и суммируются.

Справочно по всем 1 544 строкам у Hukyl CER {pct(b[7])}% и WER {pct(b[8])}%. При объединении использованы сохранённые результаты первых 100 строк на CPU и новый прогон на GPU. Усреднение процентов не применялось.

Построчные результаты содержатся в hukyl_remaining.jsonl. Поле raw хранит декодированный текст до нормализации, Hukyl_beam4 — текст для оценки. Общая таблица находится в summary_with_hukyl.csv. Для пересчёта запустите python verify_hukyl.py. Предыдущие материалы сохранены без изменений.
"""
(root / "report_hukyl.md").write_text(text, encoding="utf8")
