import sys
from prepare import ROOT, WIDTHS

sys.path.insert(0, str(ROOT.parent / ".cuda_v2"))
import json, time, random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rapidfuzz.distance import Levenshtein


def conv(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class CRNNv2(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.cnn = nn.Sequential(
            conv(1, 48, 2),
            conv(48, 96, 2),
            Residual(96),
            conv(96, 160, (2, 1)),
            Residual(160),
            nn.Dropout2d(0.08),
            conv(160, 256, (2, 1)),
            Residual(256),
            nn.Conv2d(256, 320, (3, 1), bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(),
        )
        self.rnn = nn.LSTM(
            320, 256, 2, dropout=0.2, bidirectional=True, batch_first=True
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, n))

    def forward(self, x):
        z = (
            self.cnn(x.contiguous(memory_format=torch.channels_last))
            .squeeze(2)
            .transpose(1, 2)
        )
        return self.head(self.rnn(z)[0]).float().log_softmax(-1)


def norm(t):
    return " ".join(t.split()).replace("ё", "е").replace("Ё", "Е")


def decode(logp, abc):
    result = []
    for row in logp.argmax(-1).tolist():
        result.append(
            "".join(
                abc[c - 1]
                for i, c in enumerate(row)
                if c and (i == 0 or c != row[i - 1])
            )
        )
    return result


def augment(x):
    n, _, h, w = x.shape
    a = torch.rand(n, 6, device=x.device) * 2 - 1
    matrix = torch.stack(
        [
            1 + 0.1 * a[:, 0],
            0.17 * a[:, 1] * h / w,
            5 * a[:, 2] / w,
            0.012 * a[:, 3] * w / h,
            1 + 0.07 * a[:, 4],
            0.055 * a[:, 5],
        ],
        1,
    )
    grid = F.affine_grid(matrix.view(n, 2, 3), x.size(), align_corners=False)
    y = F.grid_sample(x - 1, grid, align_corners=False) + 1
    return (y + 0.045 * torch.randn_like(y)).clamp_(-1, 1)


def train():
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(42)
    random.seed(42)
    rows = json.loads((ROOT / "split.json").read_text("utf8"))
    abc = "".join(sorted(set("".join(t for _, t, _, _, v in rows if not v))))
    idx = {c: i + 1 for i, c in enumerate(abc)}
    images = {
        w: torch.from_numpy(np.load(ROOT / f"images{w}.npy")).cuda() for w in WIDTHS
    }
    model = CRNNv2(len(abc) + 1).cuda()
    model.cnn.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, fused=True)
    groups = {
        (w, v): [(i, t) for _, t, u, i, b in rows if w == u and b == v]
        for w in WIDTHS
        for v in (False, True)
    }

    def batches(v):
        parts = []
        for (w, b), data in groups.items():
            if b != v:
                continue
            if not v:
                random.shuffle(data)
            size = 192 if w <= 224 else 64
            for j in range(0, len(data), size):
                parts.append((w, data[j : j + size]))
        if not v:
            random.shuffle(parts)
        return parts

    def load(w, part):
        ids, texts = zip(*part)
        x = (
            images[w]
            .index_select(0, torch.tensor(ids, device="cuda"))
            .unsqueeze(1)
            .float()
            / 127.5
            - 1
        )
        return x, texts

    epochs = 22
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        epochs=epochs,
        steps_per_epoch=len(batches(False)),
        pct_start=0.1,
        cycle_momentum=False,
    )
    best = float("inf")
    if (ROOT / "best.pt").exists():
        raise FileExistsError("Use a new run directory to preserve best.pt")
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for step, (w, part) in enumerate(batches(False)):
            x, texts = load(w, part)
            if epoch <= epochs - 2 and random.random() < 0.85:
                x = augment(x)
            targets = torch.tensor(
                [idx[c] for t in texts for c in t], device="cuda", dtype=torch.int32
            )
            lengths = torch.tensor(
                list(map(len, texts)), device="cuda", dtype=torch.int32
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x)
            loss = F.ctc_loss(
                p.transpose(0, 1).contiguous(),
                targets,
                torch.full_like(lengths, w // 4),
                lengths,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
            if step % 100 == 0:
                print(
                    epoch,
                    step,
                    round(loss.item(), 4),
                    round(time.perf_counter() - start, 1),
                )
        model.eval()
        errors = chars = 0
        with torch.inference_mode():
            for w, part in batches(True):
                x, texts = load(w, part)
                for t, h in zip(texts, decode(model(x), abc)):
                    errors += Levenshtein.distance(norm(t), norm(h))
                    chars += len(norm(t))
        cer = errors / chars
        print(
            "epoch",
            epoch,
            "loss",
            torch.stack(losses).mean().item(),
            "val_cer",
            cer,
            "seconds",
            time.perf_counter() - start,
        )
        if cer < best:
            best = cer
            torch.save(
                dict(state=model.state_dict(), abc=abc, epoch=epoch, val_cer=cer),
                ROOT / "temp.pt",
            )
            (ROOT / "temp.pt").replace(ROOT / "best.pt")


if __name__ == "__main__":
    train()
