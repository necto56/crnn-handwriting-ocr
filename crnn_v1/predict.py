# predict.py
import argparse
import cv2
import numpy as np
import torch

from config import IMG_HEIGHT, IMG_WIDTH, CHECKPOINT_DIR, DEVICE
from model import CRNN
from utils import greedy_decode
import os


def preprocess(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(img_path)

    h, w = img.shape[:2]
    new_w = int(w * (IMG_HEIGHT / h))
    new_w = min(new_w, IMG_WIDTH)
    img = cv2.resize(img, (new_w, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    if new_w < IMG_WIDTH:
        pad = np.ones((IMG_HEIGHT, IMG_WIDTH - new_w), dtype=np.uint8) * 255
        img = np.hstack([img, pad])
    else:
        img = img[:, :IMG_WIDTH]

    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    img = np.expand_dims(img, 0)   # (1, H, W)
    img = np.expand_dims(img, 0)   # (1, 1, H, W)
    return torch.from_numpy(img).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Путь к изображению строки")
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "best_model.pth"))
    args = parser.parse_args()

    model = CRNN().to(DEVICE)
    ckpt = torch.load(args.checkpoint, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x = preprocess(args.image).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        log_probs = logits.log_softmax(2)
        pred = greedy_decode(log_probs)[0]

    print(f"Распознанный текст: '{pred}'")


if __name__ == "__main__":
    main()