"""Download a dataset (or take your own folder) and split it into train/val/test.

    python -m imgcls.prepare_data --dataset eurosat
    python -m imgcls.prepare_data --source path/to/my_images --name my_dataset

The source must contain one sub-folder per class. The split is stratified and
seeded, so it is reproducible. One test image per class is copied to
assets/examples/ for the demo app.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def download_eurosat(cache: Path) -> Path:
    from torchvision.datasets import EuroSAT
    EuroSAT(root=str(cache), download=True)
    return cache / "eurosat" / "2750"


def split_folder(source: Path, dest: Path, val: float = 0.15, test: float = 0.15, seed: int = 42) -> dict:
    rng = random.Random(seed)
    counts = {}
    if dest.exists():
        shutil.rmtree(dest)
    for class_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMG_EXT)
        rng.shuffle(files)
        n_val, n_test = int(len(files) * val), int(len(files) * test)
        parts = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        for split, items in parts.items():
            out = dest / split / class_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy2(f, out / f.name)
        counts[class_dir.name] = {k: len(v) for k, v in parts.items()}
    return counts


def copy_examples(dest: Path, examples: Path) -> None:
    examples.mkdir(parents=True, exist_ok=True)
    for class_dir in sorted((dest / "test").iterdir()):
        first = sorted(class_dir.iterdir())[0]
        shutil.copy2(first, examples / f"{class_dir.name}{first.suffix.lower()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["eurosat"], help="download a public dataset")
    parser.add_argument("--source", type=Path, help="your own folder with one sub-folder per class")
    parser.add_argument("--name", default=None, help="output name under data/ (default: dataset name)")
    args = parser.parse_args()
    if not (args.dataset or args.source):
        parser.error("give --dataset or --source")

    source = download_eurosat(ROOT / "data" / "_downloads") if args.dataset else args.source
    name = args.name or args.dataset or args.source.name
    dest = ROOT / "data" / name
    counts = split_folder(source, dest)
    copy_examples(dest, ROOT / "assets" / "examples")

    total = {s: sum(c[s] for c in counts.values()) for s in ("train", "val", "test")}
    print(f"{len(counts)} classes -> {dest}")
    print(f"images: {total}")


if __name__ == "__main__":
    main()
