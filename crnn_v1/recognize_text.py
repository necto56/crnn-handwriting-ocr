# recognize_text.py
import cv2
import numpy as np
import torch
import os
import argparse
from config import IMG_HEIGHT, IMG_WIDTH, CHECKPOINT_DIR, DEVICE
from model import CRNN
from utils import greedy_decode

model = CRNN().to(DEVICE)
ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "best_model.pth"), map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()


def preprocess_line(img_line):
    h, w = img_line.shape[:2]
    new_w = int(w * (IMG_HEIGHT / h))

    if new_w > IMG_WIDTH:
        img_line = cv2.resize(img_line, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    else:
        img_line = cv2.resize(img_line, (new_w, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        pad = np.ones((IMG_HEIGHT, IMG_WIDTH - new_w), dtype=np.uint8) * 255
        img_line = np.hstack([img_line, pad])

    img_line = img_line.astype(np.float32) / 255.0
    img_line = (img_line - 0.5) / 0.5
    img_line = np.expand_dims(img_line, 0)
    img_line = np.expand_dims(img_line, 0)
    return torch.from_numpy(img_line).float()


def recognize_full_text(image_path):
    print(f"Обработка: {image_path}")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)

    # 1. Бинаризация (адаптивная, чтобы побороть тени)
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5)

    # 2. Поиск строк
    horizontal_sum = np.sum(thresh, axis=1)
    threshold_value = 15

    in_line = False
    lines = []
    start_y = 0

    for y in range(len(horizontal_sum)):
        if horizontal_sum[y] > threshold_value and not in_line:
            in_line = True
            start_y = y
        elif horizontal_sum[y] <= threshold_value and in_line:
            in_line = False
            crop_y1 = max(0, start_y - 3)
            crop_y2 = min(img.shape[0], y + 3)
            if crop_y2 - crop_y1 > 10:
                lines.append(img[crop_y1:crop_y2, :])

    print(f"Найдено строк: {len(lines)}")

    # 3. Распознавание
    full_text = []
    for i, line_img in enumerate(lines):
        x = preprocess_line(line_img).to(DEVICE)
        with torch.no_grad():
            pred = greedy_decode(model(x).log_softmax(2))[0]
        print(f"  Строка {i + 1}: '{pred}'")
        full_text.append(pred)
        cv2.imwrite(f"line_{i + 1}.png", line_img)

    return "\n".join(full_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    text = recognize_full_text(args.image)
    print("\n" + "=" * 50)
    print("РАСПОЗНАННЫЙ ТЕКСТ:")
    print("=" * 50)
    print(text)