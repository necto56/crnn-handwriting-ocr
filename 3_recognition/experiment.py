from pathlib import Path
import sys, cv2, json, time

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
sys.path.insert(0, str(PROJECT / "2_language_model"))
from language import (
    BASE,
    load_weights,
    RussianLM,
    beam,
    CRNNv2,
    np,
    torch,
    norm,
    scores,
)
from prepare import WIDTHS
from torch.nn.functional import ctc_loss


def prepare(path):
    x = cv2.imread(str(path), 0)
    if x is None:
        raise IOError(path)
    h, w = x.shape
    bg = np.percentile(x, 90)
    mask = x < bg * 0.68
    density = mask.mean(1)
    # Detect a dense narrow band of small print above a larger handwritten line.
    top = int(0.10 * h) + np.argmax(density[int(0.10 * h) : int(0.38 * h)])
    cut = top + 1 + np.argmin(density[top + 1 : int(0.56 * h)])
    edges = np.count_nonzero(np.diff(mask[top]), axis=0)
    trim = (
        w > 4 * h
        and density[top] > 0.35
        and edges > 4 * w / h
        and density[cut] < 0.28 * density[top]
        and density[int(0.58 * h) :].max() > 0.14
    )
    if trim:
        x = x[cut:]
    return x, w * 44 / h, bool(trim)


def render(item, scale, contrast):
    x, w, _ = item
    w = min(752, max(4, round(w * scale)))
    size = next(u for u in WIDTHS if u >= w + 16)
    im = np.full((48, size), 255, np.uint8)
    if contrast:
        lo, hi = np.percentile(x, [1, 90])
        x = np.clip((x.astype("f") - lo) * 255 / max(hi - lo, 50), 0, 255).astype(
            "uint8"
        )
    im[2:46, 8 : w + 8] = cv2.resize(
        x,
        (w, 44),
        interpolation=cv2.INTER_AREA if x.shape[0] > 44 else cv2.INTER_LINEAR,
    )
    return im


def init():
    ck = load_weights(BASE)
    net = CRNNv2(len(ck["abc"]) + 1)
    net.load_state_dict(ck["state"])
    return net.cuda().eval(), ck["abc"], RussianLM()


@torch.inference_mode()
def run(model, items, alphas):
    net, abc, lm = model
    idx = {c: i + 1 for i, c in enumerate(abc)}
    views = [(1, False), (0.83, True), (1.2, True)]
    output = {(mode, a): [] for mode in ("single", "multi") for a in alphas}
    for start in range(0, len(items), 32):
        batch = items[start : start + 32]
        allp = []
        for scale, contrast in views:
            imgs = [render(item, scale, contrast) for item in batch]
            group = {}
            for i, x in enumerate(imgs):
                group.setdefault(x.shape[1], []).append(i)
            ps = [None] * len(batch)
            for ids in group.values():
                tensor = (
                    torch.from_numpy(np.stack([imgs[i] for i in ids]))
                    .cuda()[:, None]
                    .float()
                    / 127.5
                    - 1
                )
                for i, p in zip(ids, net(tensor).cpu()):
                    ps[i] = p
            allp.append(ps)
        for ps in zip(*allp):
            paths = [beam(np.exp(p.numpy()), abc, 48) for p in ps]
            candidates = list(dict.fromkeys(s for path in paths for s, _ in path))
            language = np.array([lm.score(s) for s in candidates])
            lens = torch.tensor(
                [len(s) for s in candidates], dtype=torch.int32, device="cuda"
            )
            labels = torch.tensor(
                [idx[c] for s in candidates for c in s],
                dtype=torch.int32,
                device="cuda",
            )
            visual = []
            for p in ps:
                z = p.cuda()[:, None, :].expand(-1, len(candidates), -1).contiguous()
                visual.append(
                    -ctc_loss(
                        z, labels, torch.full_like(lens, len(p)), lens, reduction="none"
                    )
                )
            total = torch.stack(visual).mean(0).cpu().numpy()
            for a in alphas:
                output["single", a].append(
                    norm(
                        max(paths[0], key=lambda pair: pair[1] + a * lm.score(pair[0]))[
                            0
                        ]
                    )
                )
                output["multi", a].append(
                    norm(candidates[np.argmax(total + a * language)])
                )
    return output


if __name__ == "__main__":
    model = init()
    split = json.loads((BASE / "split.json").read_text("utf8"))
    val = [(PROJECT / "data/train" / name, norm(t)) for name, t, w, i, v in split if v]
    inputs = [prepare(path) for path, t in val]
    print("validation trimmed", sum(x[2] for x in inputs))
    start = time.perf_counter()
    res = run(model, inputs, [0.35, 0.5, 0.65, 0.8, 1.0])
    grid = {k: scores([t for path, t in val], v) for k, v in res.items()}
    chosen = min(grid, key=grid.get)
    print(grid, chosen, time.perf_counter() - start)
    rows = [
        json.loads(s)
        for s in (PROJECT / "2_language_model/predictions.jsonl").read_text("utf8").splitlines()
    ]
    inputs = [prepare(PROJECT / r["path"]) for r in rows]
    print("test trimmed", sum(x[2] for x in inputs))
    start = time.perf_counter()
    out = run(model, inputs, [chosen[1]])
    elapsed = time.perf_counter() - start
    results = {}
    for (mode, a), pred in out.items():
        results[mode] = scores([r["ref"] for r in rows], pred)
        for r, y, item in zip(rows, pred, inputs, strict=True):
            r["v4_" + mode] = y
            r["trim"] = item[2]
    print(results, elapsed)
    (OUT / "metrics.json").write_text(
        json.dumps(
            dict(
                validation={str(k): v for k, v in grid.items()},
                chosen=chosen,
                test=results,
                seconds=elapsed,
            ),
            indent=2,
        )
    )
    (OUT / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
