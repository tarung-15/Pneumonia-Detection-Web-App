"""Use the same image geometry and normalization in training and serving."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .images import SIZE

ROOT = Path(__file__).resolve().parent
CLASSES = ("Normal", "Pneumonia")


def transform(training=False, flip=False):
    ops = [transforms.RandomRotation(10, interpolation=transforms.InterpolationMode.BILINEAR)
           ] if training else []
    if training and flip:
        ops.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(ops + [
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])


class Cohort(Dataset):
    def __init__(self, root, part, *, augment=False, flip=False):
        self.root = root
        seal = json.loads((root / "seal.json").read_text())
        path = root / f"{part}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != seal["partitions"][part]["sha256"]:
            raise ValueError(f"{part} manifest checksum mismatch")
        with path.open(newline="", encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))
        self.labels = [int(r["label"]) for r in self.rows]
        self.groups = {r["group"] for r in self.rows}
        self.keys = {r["key"] for r in self.rows}
        if len(self.keys) != len(self.rows) or set(self.labels) != {0, 1}:
            raise ValueError(f"Invalid {part} manifest")
        if augment and part != "train":
            raise ValueError("Augmentation is reserved for training")
        self.encode = transform(augment, flip)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        key = self.rows[index]["key"]
        image = np.load(self.root / "images" / f"{key}.npy", allow_pickle=False)
        if image.shape != (SIZE, SIZE, 1) or image.dtype != np.uint8:
            raise ValueError("Invalid prepared image")
        return self.encode(Image.fromarray(image[..., 0])), self.labels[index]
