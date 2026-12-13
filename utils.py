# utils.py
"""
Утилиты для CRNN + CTC:
- Greedy CTC decoder
- CTC Beam Search decoder (быстрый и точный)
- Метрики CER / WER
"""

import numpy as np
from config import IDX2CHAR, BLANK_IDX


# ============================================================
# 1. Greedy CTC decoder (быстрый, используется при обучении)
# ============================================================
def greedy_decode(log_probs):
    """
    Жадный декодер CTC.

    log_probs: тензор [T, B, C] (как отдаёт модель для CTC)
               или [B, T, C] — определяется по эвристике.
    Возвращает: список строк длиной B.
    """
    # Приводим к [B, T, C]
    if log_probs.dim() == 3:
        # Эвристика: для CTC-модели T (время) обычно >> B (батч)
        if log_probs.shape[0] > log_probs.shape[1]:
            log_probs = log_probs.transpose(0, 1)  # [T,B,C] -> [B,T,C]

    preds = log_probs.argmax(dim=2)  # [B, T]
    results = []
    for pred in preds:
        prev = None
        chars = []
        for idx in pred.cpu().numpy():
            idx = int(idx)
            if idx != prev and idx != BLANK_IDX:
                chars.append(IDX2CHAR.get(idx, ""))
            prev = idx
        results.append("".join(chars))
    return results


# ============================================================
# 2. CTC Beam Search decoder (медленнее, но точнее)
# ============================================================
def ctc_beam_search_decode_single(log_probs, beam_width=10, blank=BLANK_IDX,
                                  top_k_chars=10):
    """
    CTC beam search для одного изображения.

    log_probs: np.ndarray [T, C] — логарифмы вероятностей (после log_softmax).
    beam_width: ширина луча (10–20 обычно достаточно).
    blank: индекс blank-токена.
    top_k_chars: на каждом шаге рассматриваем только top-K самых вероятных
                 символов (для скорости; 5–10 обычно хватает).

    Возвращает: tuple индексов символов (без blank и без повторов).
    """
    T, C = log_probs.shape
    if top_k_chars is None or top_k_chars > C:
        top_k_chars = C

    # beams: dict[(prefix_tuple, last_char_or_None)] -> log_prob
    beams = {(tuple(), None): 0.0}

    for t in range(T):
        # top-K самых вероятных символов на этом шаге (считаем один раз)
        top_chars = np.argsort(-log_probs[t])[:top_k_chars]

        new_beams = {}
        for (prefix, last_char), prob in beams.items():
            # --- 1. Расширение blank (сбрасывает last_char) ---
            key_blank = (prefix, None)
            p_blank = prob + log_probs[t, blank]
            if key_blank in new_beams:
                new_beams[key_blank] = np.logaddexp(new_beams[key_blank], p_blank)
            else:
                new_beams[key_blank] = p_blank

            # --- 2. Расширение символами ---
            for c in top_chars:
                c_int = int(c)
                if c_int == blank:
                    continue
                p_c = prob + log_probs[t, c_int]

                if c_int == last_char:
                    # Повтор того же символа подряд — CTC сворачивает,
                    # префикс НЕ растёт, но last_char остаётся c_int
                    key = (prefix, c_int)
                else:
                    # Новый символ — префикс растёт
                    key = (prefix + (c_int,), c_int)

                if key in new_beams:
                    new_beams[key] = np.logaddexp(new_beams[key], p_c)
                else:
                    new_beams[key] = p_c

        # Оставляем только beam_width лучших гипотез
        beams = dict(sorted(new_beams.items(), key=lambda x: -x[1])[:beam_width])

    # Лучший префикс
    best_prefix = max(beams.items(), key=lambda x: x[1])[0][0]
    return best_prefix


def beam_search_decode(log_probs_batch, beam_width=10, blank=BLANK_IDX):
    """
    Batch-версия CTC beam search.
    log_probs_batch: тензор [T, B, C] или [B, T, C].
    Возвращает: список строк.
    """
    # Приводим к [B, T, C]
    if log_probs_batch.dim() == 3:
        if log_probs_batch.shape[0] > log_probs_batch.shape[1]:
            log_probs_batch = log_probs_batch.transpose(0, 1)

    probs_np = log_probs_batch.detach().cpu().numpy()  # [B, T, C]
    results = []
    for b in range(probs_np.shape[0]):
        prefix = ctc_beam_search_decode_single(
            probs_np[b], beam_width=beam_width, blank=blank
        )
        text = "".join([IDX2CHAR.get(int(i), "") for i in prefix])
        results.append(text)
    return results


# ============================================================
# 3. Метрики: CER и WER
# ============================================================
def _levenshtein(a, b):
    """Расстояние Левенштейна между двумя последовательностями (строками/списками)."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            ins = prev[j] + 1
            dele = curr[j - 1] + 1
            sub = prev[j - 1] + (ca != cb)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def compute_cer_wer(refs, hyps):
    """
    Считает CER и WER. Устойчива к небольшому расхождению длин
    (например, если один батч потерялся) — выводит предупреждение
    и считает по минимальной длине.
    """
    if len(refs) != len(hyps):
        print(f"[WARN] compute_cer_wer: len(refs)={len(refs)} != len(hyps)={len(hyps)}")
        print(f"[WARN] Считаю метрики по min-длине = {min(len(refs), len(hyps))}")
        min_len = min(len(refs), len(hyps))
        refs = refs[:min_len]
        hyps = hyps[:min_len]

    total_char_err = 0
    total_char_len = 0
    total_word_err = 0
    total_word_len = 0

    for ref, hyp in zip(refs, hyps):
        ref = ref.strip()
        hyp = hyp.strip()

        total_char_err += _levenshtein(ref, hyp)
        total_char_len += len(ref)

        ref_words = ref.split()
        hyp_words = hyp.split()
        total_word_err += _levenshtein(ref_words, hyp_words)
        total_word_len += len(ref_words)

    cer = total_char_err / total_char_len if total_char_len > 0 else 0.0
    wer = total_word_err / total_word_len if total_word_len > 0 else 0.0
    return cer, wer