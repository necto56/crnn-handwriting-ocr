from pathlib import Path
import sys, json
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "1_training"
sys.path.insert(0, str(BASE))
from train_v2 import CRNNv2


def norm(t):
    return " ".join(t.split()).replace("ё", "е").replace("Ё", "Е")


def scores(refs, hyps):
    def rate(split):
        pairs = [
            (split(norm(x)), split(norm(y))) for x, y in zip(refs, hyps, strict=True)
        ]
        return (
            100
            * sum(Levenshtein.distance(a, b) for a, b in pairs)
            / sum(len(a) for a, b in pairs)
        )

    return rate(list), rate(str.split)


def load_weights(folder):
    return torch.load(folder / "best.pt", map_location="cpu", weights_only=True)


from collections import Counter
import math, re, gzip, functools

sys.path.insert(0, str(ROOT / "deps"))
import msgpack


class RussianLM:
    def __init__(self):
        with gzip.open(ROOT / "deps/wordfreq/data/large_ru.msgpack.gz") as f:
            buckets = msgpack.unpack(f)[1:]
        self.freq = {
            w.replace("ё", "е"): 10 ** (-i / 100)
            for i, b in enumerate(buckets)
            for w in b
        }
        self.uni = Counter()
        self.bi = Counter()
        texts = [
            t
            for _, t, w, i, v in json.loads((BASE / "split.json").read_text("utf8"))
            if not v
        ]
        texts.extend((ROOT / "corpus.txt").read_text("utf8").splitlines())
        for s in texts:
            words = re.findall("[а-я]+", norm(s).lower())
            self.uni.update(words)
            self.bi.update(zip(words, words[1:]))
        self.total = sum(self.uni.values())

    @functools.lru_cache(maxsize=250000)
    def score(self, s):
        words = re.findall("[а-я]+", norm(s).lower())
        result = 0.0
        prev = None
        for w in words:
            p = 0.8 * self.freq.get(w, 0) + 0.2 * self.uni[w] / self.total
            if prev and self.bi[prev, w]:
                p += 0.05 * self.bi[prev, w] / (self.uni[prev] + 100)
            result += math.log(p + 1e-10) + 9 + 0.95 * min(len(w), 12)
            prev = w
        return result


def beam(p, abc, width=32):
    # CTC prefix probabilities ending in blank and in nonblank.
    beams = {"": (1.0, 0.0)}
    for row in p:
        if row[0] > 0.99999:
            beams = {s: (b + c, 0.0) for s, (b, c) in beams.items()}
            continue
        choices = [(abc[i - 1], float(row[i])) for i in np.flatnonzero(row > 1e-5) if i]
        choices = sorted(choices, key=lambda a: -a[1])[:12]
        nxt = {}
        blank = float(row[0])
        for s, (b, c) in beams.items():
            same = nxt.setdefault(s, [0.0, 0.0])
            same[0] += (b + c) * blank
            for ch, q in choices:
                if s.endswith(ch):
                    same[1] += c * q
                    score = b * q
                else:
                    score = (b + c) * q
                if score:
                    nxt.setdefault(s + ch, [0.0, 0.0])[1] += score
        rank = sorted(nxt.items(), key=lambda x: -sum(x[1]))[:width]
        cutoff = sum(rank[0][1]) * 1e-7
        beams = {s: v for s, v in rank if sum(v) > cutoff}
    return [(s, math.log(sum(v))) for s, v in beams.items()]
