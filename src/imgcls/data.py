"""Datasets, transforms and loaders. Any folder laid out as split/class/image.jpg works."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size: int, train: bool, vertical_flip: bool = False):
    if train:
        aug = [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
        if vertical_flip:  # fine for top-down imagery (satellite, microscopy), wrong for everyday photos
            aug.append(transforms.RandomVerticalFlip())
        aug.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15))
    else:
        aug = [transforms.Resize(int(img_size * 1.14)), transforms.CenterCrop(img_size)]
    return transforms.Compose([*aug, transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def limit_per_class(ds: datasets.ImageFolder, n: int | None):
    """Take at most n images per class (quick experiments and tests)."""
    if not n:
        return ds
    seen: dict = defaultdict(int)
    keep = []
    for i, (_, label) in enumerate(ds.samples):
        if seen[label] < n:
            keep.append(i)
            seen[label] += 1
    return Subset(ds, keep)


def make_loaders(data_dir: str | Path, img_size: int, batch_size: int, workers: int = 4,
                 vertical_flip: bool = False, limit: int | None = None):
    data_dir = Path(data_dir)
    splits = {}
    for split in ("train", "val", "test"):
        ds = datasets.ImageFolder(data_dir / split, build_transforms(img_size, split == "train", vertical_flip))
        splits[split] = limit_per_class(ds, limit)
    classes = datasets.ImageFolder(data_dir / "train").classes
    pin = torch.cuda.is_available()
    loaders = {
        split: DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=workers,
                          pin_memory=pin, persistent_workers=workers > 0)
        for split, ds in splits.items()
    }
    return loaders, classes
