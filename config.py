# config.py
import os
import torch

# ---------- Пути ----------
DATA_DIR = "data"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train")
TEST_IMG_DIR = os.path.join(DATA_DIR, "test")
TRAIN_LABELS = os.path.join(DATA_DIR, "train_labels.txt")
TEST_LABELS = os.path.join(DATA_DIR, "test_labels.txt")

CHECKPOINT_DIR = "checkpoints"

# ---------- Параметры изображения ----------
IMG_HEIGHT = 32
IMG_WIDTH = 512
CHANNELS = 1

# ---------- Алфавит ----------
# Добавляем пробел, строчные, заглавные буквы и дефис
ALPHABET = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя-АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
BLANK_IDX = 0
NUM_CLASSES = len(ALPHABET) + 1
CHAR2IDX = {ch: i + 1 for i, ch in enumerate(ALPHABET)}
IDX2CHAR = {i + 1: ch for i, ch in enumerate(ALPHABET)}
IDX2CHAR[BLANK_IDX] = ""

# ---------- Гиперпараметры ----------
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
HIDDEN_SIZE = 256
DROPOUT = 0.3
GRAD_CLIP = 5.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
NUM_WORKERS = 0 # На Windows лучше ставить 0, чтобы не было ошибок с памятью