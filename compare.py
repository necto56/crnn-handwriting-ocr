# compare.py
import os
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from config import TEST_IMG_DIR, TEST_LABELS, CHECKPOINT_DIR, BATCH_SIZE, DEVICE, NUM_WORKERS
from dataset import TextDataset, collate_fn
from model import CRNN
from utils import beam_search_decode, compute_cer_wer


# ============================================================
# 1. Ваша модель (CRNN + beam search)
# ============================================================
def eval_crnn(loader):
    model = CRNN().to(DEVICE)
    ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "best_model.pth"), map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    refs, hyps = [], []
    t0 = time.time()
    with torch.no_grad():
        for images, _, _, texts in loader:
            images = images.to(DEVICE)
            logits = model(images)
            log_probs = logits.log_softmax(2)
            preds = beam_search_decode(log_probs, beam_width=10)
            refs.extend(texts)
            hyps.extend(preds)
    dt = time.time() - t0
    return refs, hyps, dt


# ============================================================
# 2. Универсальная функция для TrOCR
# ============================================================
def eval_trocr(loader, model_name, max_images=100):
    print(f"  [TrOCR] Загрузка модели: {model_name}")
    try:
        processor = TrOCRProcessor.from_pretrained(model_name)
        model = VisionEncoderDecoderModel.from_pretrained(model_name).to(DEVICE)
        model.eval()
    except Exception as e:
        print(f"  [ОШИБКА] Не удалось загрузить {model_name}: {e}")
        return [], [], 0, 0

    refs, hyps = [], []
    t0 = time.time()
    count = 0

    with torch.no_grad():
        for images, _, _, texts in loader:
            for i in range(images.size(0)):
                if count >= max_images:
                    break

                img_np = images[i, 0].cpu().numpy()
                img_np = ((img_np * 0.5 + 0.5) * 255).astype(np.uint8)
                img_pil = Image.fromarray(cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB))

                pixel_values = processor(images=img_pil, return_tensors="pt").pixel_values.to(DEVICE)
                generated_ids = model.generate(pixel_values, max_new_tokens=64)
                pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

                refs.append(texts[i])
                hyps.append(pred)
                count += 1
            if count >= max_images:
                break

    dt = time.time() - t0
    total_time = (dt / count) * len(loader.dataset) if count > 0 else 0
    print(f"  [TrOCR] Обработано {count} изображений за {dt:.1f}s, экстраполяция: {total_time:.1f}s")
    return refs, hyps, dt, total_time


# ============================================================
# MAIN
# ============================================================
def main():
    ds = TextDataset(TEST_IMG_DIR, TEST_LABELS, augment=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, collate_fn=collate_fn)
    n = len(ds)
    print(f"Тестовых примеров в датасете: {n}\n")

    results = {}

    # --- 1. CRNN ---
    print(">>> 1. CRNN (Ваша модель, beam search)")
    refs, hyps, dt = eval_crnn(loader)
    c, w = compute_cer_wer(refs, hyps)
    results["CRNN (Ваша)"] = (c, w, dt, dt / n * 1000)
    print(f"  CER={c:.4f}  WER={w:.4f}  время={dt:.1f}s\n")

    # --- 2. Hukyl (оставляем как есть) ---
    print(">>> 2. TrOCR (Hukyl/trocr-kgb-archive)")
    refs, hyps, dt, dt_total = eval_trocr(loader, "Hukyl/trocr-kgb-archive", max_images=100)
    if refs:
        c, w = compute_cer_wer(refs, hyps)
        results["TrOCR (Hukyl)"] = (c, w, dt_total, dt_total / n * 1000)
        print(f"  CER={c:.4f}  WER={w:.4f}  (экстраполировано: {dt_total:.1f}s)\n")
    else:
        print("  [ПРОПУЩЕНО]\n")

    # --- 3. Daniil-Domino (НОВЫЙ СИЛЬНЫЙ КОНКУРЕНТ) ---
    print(">>> 3. TrOCR (Daniil-Domino/trocr-base-ru-dialectic)")
    refs, hyps, dt, dt_total = eval_trocr(loader, "Daniil-Domino/trocr-base-ru-dialectic", max_images=100)
    if refs:
        c, w = compute_cer_wer(refs, hyps)
        results["TrOCR (Daniil-Domino)"] = (c, w, dt_total, dt_total / n * 1000)
        print(f"  CER={c:.4f}  WER={w:.4f}  (экстраполировано: {dt_total:.1f}s)\n")
    else:
        print("  [ПРОПУЩЕНО]\n")

    # --- Итоговая таблица ---
    print("\n" + "=" * 80)
    print(f"{'Метод':<24}{'CER, %':<12}{'WER, %':<12}{'Всего, s':<12}{'мс/стр':<12}")
    print("-" * 80)
    for name, (c, w, dt, ms) in results.items():
        print(f"{name:<24}{c * 100:<12.2f}{w * 100:<12.2f}{dt:<12.1f}{ms:<12.1f}")
    print("=" * 80)


if __name__ == "__main__":
    main()