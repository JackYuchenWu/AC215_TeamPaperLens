"""Shard loading, the class-balanced batch sampler and the image/text collation.

Every batch comes from one cuisine (one source) and holds ``classes_per_batch`` classes with
``images_per_class`` photos each, so the other dishes of the batch are the kind of negatives a real
menu provides, and every class text has several positive images (multi-positive sigmoid loss).
"""

from __future__ import annotations

import io
import json
import random
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

from dishmatch_core.prompts import FOOD_TEMPLATE


# --- shards ---------------------------------------------------------------------------------------

def read_shard(path: Path) -> Iterator[tuple[str, bytes, dict]]:
    pending: dict[str, dict] = {}
    with tarfile.open(path, "r") as tar:
        for m in tar:
            if not m.isfile():
                continue
            key, ext = m.name.rsplit(".", 1)
            slot = pending.setdefault(key, {})
            slot[ext] = tar.extractfile(m).read()
            if "jpg" in slot and "json" in slot:
                yield key, slot["jpg"], json.loads(slot["json"].decode("utf-8"))
                del pending[key]


class ShardStore:
    """All JPEG bytes of one split in a single numpy buffer (shared copy-on-write by loader workers)."""

    def __init__(self, data_dir: str | Path, split: str, limit: int = 0, per_source_limit: int = 0) -> None:
        paths = sorted((Path(data_dir) / "shards").glob(f"{split}-*.tar"))
        if not paths:
            raise FileNotFoundError(f"no {split} shards under {data_dir}/shards (run finetune-data first)")
        chunks, offsets, class_ids, sources = [], [0], [], []
        per_source: dict[str, int] = defaultdict(int)
        for p in paths:
            for _, jpg, meta in read_shard(p):
                if per_source_limit and per_source[meta["source"]] >= per_source_limit:
                    continue
                per_source[meta["source"]] += 1
                chunks.append(np.frombuffer(jpg, dtype=np.uint8))
                offsets.append(offsets[-1] + len(jpg))
                class_ids.append(meta["class_id"])
                sources.append(meta["source"])
                if limit and len(class_ids) >= limit:
                    break
            if limit and len(class_ids) >= limit:
                break
        self.buf = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
        self.offsets = np.array(offsets, dtype=np.int64)
        self.class_ids = np.array(class_ids, dtype=np.int64)
        self.sources = np.array(sources)
        self.split = split

    def __len__(self) -> int:
        return len(self.class_ids)

    def image(self, i: int) -> Image.Image:
        raw = self.buf[self.offsets[i]:self.offsets[i + 1]].tobytes()
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def by_source(self) -> dict[str, np.ndarray]:
        return {s: np.nonzero(self.sources == s)[0] for s in sorted(set(self.sources.tolist()))}


def load_classes(data_dir: str | Path) -> list[dict]:
    return json.loads((Path(data_dir) / "classes.json").read_text(encoding="utf-8"))


# --- texts ------------------------------------------------------------------------------------------

def class_text(cls: dict, rng: random.Random, zh_prob: float) -> str:
    """Training text for one class, in the exact template the app's scorer uses."""
    if cls.get("names_zh") and rng.random() < zh_prob:
        name = rng.choice(cls["names_zh"])
    else:
        name = rng.choice(cls["names_en"])
    return FOOD_TEMPLATE.format(name.lower())


def eval_text(cls: dict, lang: str = "en") -> str:
    names = cls["names_zh"] if lang == "zh" and cls.get("names_zh") else cls["names_en"]
    return FOOD_TEMPLATE.format(names[0].lower())


# --- sampler ------------------------------------------------------------------------------------------

class ClassBalancedBatchSampler(Sampler[list[int]]):
    """P classes x K images per batch, one source per batch; deterministic given (seed, step)."""

    def __init__(self, store: ShardStore, classes_per_batch: int, images_per_class: int, steps: int,
                 source_probs: dict[str, float], seed: int, start_step: int = 0) -> None:
        self.p, self.k, self.steps, self.seed, self.start_step = classes_per_batch, images_per_class, steps, seed, start_step
        self.index: dict[str, dict[int, np.ndarray]] = {}
        for src, idx in store.by_source().items():
            per_class: dict[int, list[int]] = defaultdict(list)
            for i in idx:
                per_class[int(store.class_ids[i])].append(int(i))
            self.index[src] = {c: np.array(v) for c, v in per_class.items()}
        probs = {s: source_probs.get(s, 0.0) for s in self.index}
        if sum(probs.values()) <= 0:
            probs = {s: 1.0 for s in self.index}
        total = sum(probs.values())
        self.sources = [s for s in self.index if probs[s] > 0]
        self.weights = [probs[s] / total for s in self.sources]

    def __len__(self) -> int:
        return self.steps - self.start_step

    def batch(self, step: int) -> list[int]:
        rng = np.random.default_rng([self.seed, step])
        src = self.sources[rng.choice(len(self.sources), p=self.weights)]
        classes = list(self.index[src])
        chosen = rng.choice(classes, size=min(self.p, len(classes)), replace=False)
        out: list[int] = []
        for c in chosen:
            pool = self.index[src][int(c)]
            out += rng.choice(pool, size=self.k, replace=len(pool) < self.k).tolist()
        return out

    def __iter__(self) -> Iterator[list[int]]:
        for step in range(self.start_step, self.steps):
            yield self.batch(step)


# --- datasets + collation --------------------------------------------------------------------------

@dataclass
class ImageSpec:
    size: int
    mean: list[float]
    std: list[float]


def image_spec(processor) -> ImageSpec:
    ip = processor.image_processor
    size = ip.size.get("height") or ip.size.get("shortest_edge")
    return ImageSpec(int(size), list(ip.image_mean), list(ip.image_std))


class TrainImages(Dataset):
    def __init__(self, store: ShardStore, spec: ImageSpec) -> None:
        self.store = store
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(spec.size, scale=(0.5, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.8),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ])

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.tf(self.store.image(i)), int(self.store.class_ids[i])


class EvalImages(Dataset):
    """Exactly the serving preprocessing: the model's own image processor, no augmentation."""

    def __init__(self, store: ShardStore, processor, indices: np.ndarray | None = None) -> None:
        self.store, self.processor = store, processor
        self.indices = np.arange(len(store)) if indices is None else indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, j: int) -> torch.Tensor:
        im = self.store.image(int(self.indices[j]))
        return self.processor.image_processor(images=im, return_tensors="pt")["pixel_values"][0]


class TrainCollator:
    """Stacks images, builds one text per class in the batch and the image x text label matrix."""

    def __init__(self, classes: list[dict], tokenizer, zh_prob: float, rng: random.Random | None = None,
                 max_length: int = 64) -> None:
        self.classes, self.tokenizer, self.zh_prob, self.max_length = classes, tokenizer, zh_prob, max_length
        self.rng = rng                                        # None: the module RNG, seeded per worker

    def __call__(self, batch: list[tuple[torch.Tensor, int]]) -> dict[str, torch.Tensor]:
        pixels = torch.stack([b[0] for b in batch])
        cids = [b[1] for b in batch]
        rng = self.rng or random
        class_txt = {c: class_text(self.classes[c], rng, self.zh_prob) for c in sorted(set(cids))}
        # Labels by text, not by class id: two classes that share a text can never be one
        # another's negatives (the data stage already rejects such names; this is the safety net).
        texts = sorted(set(class_txt.values()))
        col = {t: j for j, t in enumerate(texts)}
        labels = torch.zeros(len(cids), len(texts))
        for i, c in enumerate(cids):
            labels[i, col[class_txt[c]]] = 1.0
        tok = self.tokenizer(texts, padding="max_length", max_length=self.max_length, truncation=True, return_tensors="pt")
        return {"pixel_values": pixels, "input_ids": tok["input_ids"], "labels": labels}


def worker_init(worker_id: int) -> None:
    """Distinct, reproducible augmentation and text-choice streams per loader worker."""
    info = torch.utils.data.get_worker_info()
    seed = (info.seed if info else worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
