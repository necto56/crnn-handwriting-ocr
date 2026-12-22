# evaluate.py
import os
import time
import torch
from torch.utils.data import DataLoader

from config import TEST_IMG_DIR, TEST_LABELS, CHECKPOINT_DIR, BATCH_SIZE, DEVICE, NUM_WORKERS
from dataset import TextDataset, collate_fn
from model import CRNN
from utils import greedy_decode, beam_search_decode, compute_cer_wer


def evaluate(model, loader, use_beam=True, beam_width=10):
    """
    Прогоняет модель по loader'у и возвращает (cer, wer, refs, hyps).
    use_beam=True — использует beam search (точнее, но медленнее).
    """
    model.eval()
    refs, hyps = [], []

    with torch.no_grad():
        for images, _, _, texts in loader:
            images = images.to(DEVICE)
            logits = model(images)
            log_probs = logits.log_softmax(2)

            if use_beam:
                preds = beam_search_decode(log_probs, beam_width=beam_width)
            else:
                preds = greedy_decode(log_probs)

            refs.extend(texts)
            hyps.extend(preds)

    cer, wer = compute_cer_wer(refs, hyps)
    return cer, wer, refs, hyps


def main():
    print(f"Устройство: {DEVICE}")

    ds = TextDataset(TEST_IMG_DIR, TEST_LABELS, augment=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, collate_fn=collate_fn)
    print(f"Тестовых примеров: {len(ds)}")

    model = CRNN().to(DEVICE)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print(f"Загружен чекпоинт: {ckpt_path} (epoch={ckpt.get('epoch', '?')})")

    # --- Greedy ---
    t0 = time.time()
    cer_g, wer_g, refs_g, hyps_g = evaluate(model, loader, use_beam=False)
    dt_g = time.time() - t0

    # --- Beam search ---
    t0 = time.time()
    cer_b, wer_b, refs_b, hyps_b = evaluate(model, loader, use_beam=True, beam_width=10)
    dt_b = time.time() - t0

    print("\n" + "=" * 60)
    print(f"{'Метод':<15}{'CER, %':<12}{'WER, %':<12}{'Время, s':<12}")
    print("-" * 60)
    print(f"{'Greedy':<15}{cer_g * 100:<12.2f}{wer_g * 100:<12.2f}{dt_g:<12.1f}")
    print(f"{'Beam (w=10)':<15}{cer_b * 100:<12.2f}{wer_b * 100:<12.2f}{dt_b:<12.1f}")
    print("=" * 60)

    # --- Примеры с beam search ---
    print("\nПримеры (топ-10, beam search):")
    n = min(10, len(refs_b))
    for i in range(n):
        print(f"  Эталон:  {refs_b[i]!r}")
        print(f"  Модель:  {hyps_b[i]!r}")
        print()


if __name__ == "__main__":
    main()