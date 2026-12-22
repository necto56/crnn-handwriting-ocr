# train.py
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    TRAIN_IMG_DIR, TRAIN_LABELS, TEST_IMG_DIR, TEST_LABELS,
    CHECKPOINT_DIR, BATCH_SIZE, DEVICE, NUM_WORKERS,
)
import config as _cfg
EPOCHS = getattr(_cfg, "EPOCHS", 20)   # для дообучения 20 эпох достаточно
LR = getattr(_cfg, "LR", 1e-3)

from dataset import TextDataset, collate_fn
from model import CRNN
from utils import greedy_decode, compute_cer_wer

SEED = 42


def set_seed(seed=SEED):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader):
    model.eval()
    refs, hyps = [], []
    with torch.no_grad():
        for images, _, _, texts in loader:
            images = images.to(DEVICE)
            logits = model(images)
            log_probs = logits.log_softmax(2)
            preds = greedy_decode(log_probs)
            refs.extend(texts)
            hyps.extend(preds)
    cer, wer = compute_cer_wer(refs, hyps)
    return cer, wer, refs, hyps


def main():
    set_seed()
    print(f"Устройство: {DEVICE}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
    last_path = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")

    train_ds = TextDataset(TRAIN_IMG_DIR, TRAIN_LABELS, augment=True)
    val_ds = TextDataset(TEST_IMG_DIR, TEST_LABELS, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, collate_fn=collate_fn,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, collate_fn=collate_fn)

    model = CRNN().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Обучаемых параметров: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, anneal_strategy='cos'
    )

    start_epoch = 1
    best_cer = 1.0

    # ---------- RESUME ----------
    if os.path.exists(last_path):
        print(f"[RESUME] Загружаю {last_path} (полное состояние)...")
        ckpt = torch.load(last_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_cer = ckpt.get("best_cer", 1.0)
        print(f"[RESUME] Продолжаю с эпохи {start_epoch}, best_cer={best_cer:.4f}")
    elif os.path.exists(best_path):
        print(f"[RESUME] last_checkpoint не найден, но best_model есть.")
        print(f"[RESUME] Загружаю веса из {best_path} (тонкая настройка)...")
        ckpt = torch.load(best_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        best_cer = ckpt.get("cer", 1.0)
        print(f"[RESUME] Веса загружены. Прошлый CER={best_cer:.4f}")
        print(f"[RESUME] Обучаем {EPOCHS} эпох с новым LR-циклом и аугментацией.")
    else:
        print("[START] Чекпоинтов нет, начинаем с нуля.")

    # ---------- Обучение ----------
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, (images, targets, target_lengths, _) in enumerate(train_loader):
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            target_lengths = target_lengths.to(DEVICE)

            logits = model(images)              # [T, B, C]
            log_probs = logits.log_softmax(2)
            T = log_probs.shape[0]
            B = log_probs.shape[1]
            input_lengths = torch.full((B,), T, dtype=torch.long, device=DEVICE)

            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

            if step % 100 == 0:
                print(f"  Эпоха {epoch} | Шаг {step}/{steps_per_epoch} | loss={loss.item():.4f}")

        avg_loss = epoch_loss / steps_per_epoch
        dt = time.time() - t0

        val_cer, val_wer, refs, hyps = evaluate(model, val_loader)

        print(f"\n=== Эпоха {epoch}/{EPOCHS} ===")
        print(f"  train_loss={avg_loss:.4f} | val_CER={val_cer:.4f} | val_WER={val_wer:.4f}")
        if refs:
            print(f"  Пример: {refs[0]!r} -> {hyps[0]!r}")
        print(f"  время={dt:.1f}s\n")

        if val_cer < best_cer:
            best_cer = val_cer
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "cer": val_cer,
                "wer": val_wer,
            }, best_path)
            print(f"  💾 Сохранено: {best_path} (CER={val_cer:.4f})\n")

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_cer": best_cer,
        }, last_path)


if __name__ == "__main__":
    main()