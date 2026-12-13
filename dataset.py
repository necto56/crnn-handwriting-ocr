# dataset.py
import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from config import IMG_HEIGHT, IMG_WIDTH, CHAR2IDX


class TextDataset(Dataset):
    def __init__(self, img_dir, labels_file, augment=False):
        self.img_dir = img_dir
        self.augment = augment
        self.samples = []

        with open(labels_file, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                fname = os.path.basename(parts[0].strip())
                text = parts[1].strip()
                img_path = os.path.join(img_dir, fname)
                if os.path.exists(img_path):
                    self.samples.append((img_path, text))

        print(f"[Dataset] Загружено {len(self.samples)} примеров из {img_dir}")

    def __len__(self):
        return len(self.samples)

    def _preprocess(self, img):
        h, w = img.shape[:2]
        new_w = int(w * (IMG_HEIGHT / h))
        if new_w > IMG_WIDTH:
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        else:
            img = cv2.resize(img, (new_w, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
            pad = np.ones((IMG_HEIGHT, IMG_WIDTH - new_w), dtype=np.uint8) * 255
            img = np.hstack([img, pad])
        return img

    # ---------- Аугментации ----------
    def _aug_rotate(self, img, max_angle=5):
        angle = random.uniform(-max_angle, max_angle)
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderValue=255)

    def _aug_shift(self, img, max_shift=4):
        h, w = img.shape
        tx = random.randint(-max_shift, max_shift)
        ty = random.randint(-max_shift, max_shift)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(img, M, (w, h), borderValue=255)

    def _aug_elastic(self, img, alpha=6, sigma=3):
        h, w = img.shape
        dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
        dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        return cv2.remap(img, (x + dx).astype(np.float32),
                         (y + dy).astype(np.float32),
                         cv2.INTER_LINEAR, borderValue=255)

    def _aug_blur(self, img):
        k = random.choice([3, 3, 5])
        return cv2.GaussianBlur(img, (k, k), 0)

    def _aug_noise(self, img, sigma=6):
        noise = np.random.normal(0, sigma, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def _aug_brightness_contrast(self, img):
        alpha = random.uniform(0.8, 1.2)
        beta = random.uniform(-20, 20)
        return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    def _augment(self, img):
        if random.random() < 0.7:
            img = self._aug_rotate(img, max_angle=5)
        if random.random() < 0.5:
            img = self._aug_shift(img, max_shift=4)
        if random.random() < 0.3:
            img = self._aug_elastic(img, alpha=6, sigma=3)
        if random.random() < 0.3:
            img = self._aug_blur(img)
        if random.random() < 0.3:
            img = self._aug_noise(img, sigma=6)
        if random.random() < 0.4:
            img = self._aug_brightness_contrast(img)
        return img

    def __getitem__(self, idx):
        img_path, text = self.samples[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.ones((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8) * 255

        img = self._preprocess(img)
        if self.augment:
            img = self._augment(img)

        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = np.expand_dims(img, axis=0)
        img_tensor = torch.from_numpy(img).float()

        target = [CHAR2IDX[ch] for ch in text if ch in CHAR2IDX]
        target_tensor = torch.tensor(target, dtype=torch.long)
        return img_tensor, target_tensor, text


def collate_fn(batch):
    images, targets, texts = zip(*batch)
    images = torch.stack(images, dim=0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)
    return images, targets_concat, target_lengths, texts