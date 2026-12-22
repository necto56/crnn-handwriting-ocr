import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from experiment import OUT, PROJECT, torch, json, prepare, run, init, norm, scores
import sys

sys.path.insert(0, str(OUT / "vision"))
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, logging

logging.set_verbosity_error()


@torch.inference_mode()
def main():
    old = [
        json.loads(s)
        for s in (PROJECT / "2_language_model/predictions.jsonl").read_text("utf8").splitlines()
    ]
    used = {r["dataset_idx"]: r for r in old}
    rows = []
    for i, line in enumerate(
        (PROJECT / "data/test_labels.txt").read_text("utf-8-sig").splitlines()
    ):
        f, t = line.strip().split("\t")
        path = PROJECT / "data/test" / f
        if i in used:
            assert (
                path.name == os.path.basename(used[i]["path"])
                and norm(t) == used[i]["ref"]
            )
        else:
            rows.append(
                dict(dataset_idx=i, path=str(path.relative_to(PROJECT)), ref=norm(t))
            )
    assert len(rows) == 1444
    cfg = json.loads((OUT / "metrics.json").read_text())
    mode, a = cfg["chosen"]
    print(torch.cuda.get_device_name(), mode, a)
    inputs = [prepare(PROJECT / r["path"]) for r in rows]
    hyp = run(init(), inputs, [a])[mode, a]
    for r, h, item in zip(rows, hyp, inputs, strict=True):
        r.update(v4=h, trim=item[2])
    print("v4", scores([r["ref"] for r in rows], hyp))
    repo = "Daniil-Domino/trocr-base-ru-dialectic"
    proc = TrOCRProcessor.from_pretrained(repo)
    net = VisionEncoderDecoderModel.from_pretrained(repo).cuda().eval()
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        imgs = [Image.open(PROJECT / r["path"]).convert("RGB") for r in batch]
        p = proc(images=imgs, return_tensors="pt").pixel_values.cuda()
        ids = net.generate(
            p,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            num_beams=4,
            early_stopping=True,
            length_penalty=1.0,
            no_repeat_ngram_size=0,
        )
        for r, h in zip(
            batch, proc.batch_decode(ids, skip_special_tokens=True), strict=True
        ):
            r["Daniil_beam4"] = norm(h)
        if i % 160 == 0:
            print(i)
    print("Daniil", scores([r["ref"] for r in rows], [r["Daniil_beam4"] for r in rows]))
    (OUT / "remaining.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )


if __name__ == "__main__":
    main()
