import os
import sys
import json
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
sys.path[:0] = [str(PROJECT / ".cuda_v2"), str(OUT / "vision")]
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, logging
from rapidfuzz.distance import Levenshtein

logging.set_verbosity_error()


def norm(t):
    return " ".join(t.split()).replace("ё", "е").replace("Ё", "Е")


@torch.inference_mode()
def main():
    rows = [
        json.loads(s) for s in (OUT / "remaining.jsonl").read_text("utf8").splitlines()
    ]
    used = {
        json.loads(s)["dataset_idx"]
        for s in (OUT / "predictions.jsonl").read_text("utf8").splitlines()
    }
    assert len(used) == 100 and [r["dataset_idx"] for r in rows] == [
        i for i in range(1544) if i not in used
    ]
    labels = (PROJECT / "data/test_labels.txt").read_text("utf-8-sig").splitlines()
    for r in rows:
        f, t = labels[r["dataset_idx"]].strip().split("\t")
        assert r["path"] == str(Path("data/test") / f) and norm(t) == r["ref"]
    repo = "Hukyl/trocr-kgb-archive"
    proc = TrOCRProcessor.from_pretrained(repo)
    net = VisionEncoderDecoderModel.from_pretrained(repo).cuda().eval()
    settings = dict(
        max_new_tokens=64,
        do_sample=False,
        use_cache=True,
        num_beams=4,
        early_stopping=True,
        length_penalty=1.0,
        no_repeat_ngram_size=0,
    )
    print(torch.cuda.get_device_name(), repo, settings)
    records = []
    with (OUT / "hukyl_remaining.jsonl").open("x", encoding="utf8") as out:
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            imgs = []
            for r in batch:
                with Image.open(PROJECT / r["path"]) as im:
                    imgs.append(im.convert("RGB"))
            p = proc(images=imgs, return_tensors="pt").pixel_values.cuda()
            ids = net.generate(p, **settings)
            for r, h in zip(
                batch, proc.batch_decode(ids, skip_special_tokens=True), strict=True
            ):
                item = {k: r[k] for k in ("dataset_idx", "path", "ref")}
                item.update(raw=h, Hukyl_beam4=norm(h))
                records.append(item)
                print(json.dumps(item, ensure_ascii=False), file=out)
            out.flush()
            if i % 160 == 0:
                print(len(records))
    for split in (list, str.split):
        n = sum(len(split(r["ref"])) for r in records)
        err = sum(
            Levenshtein.distance(split(r["ref"]), split(r["Hukyl_beam4"]))
            for r in records
        )
        print(len(records), err, n, 100 * err / n)


if __name__ == "__main__":
    main()
