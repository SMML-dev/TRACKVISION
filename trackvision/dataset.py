from __future__ import annotations
import csv
import random
from pathlib import Path
import cv2
import numpy as np


def load_pairs(root: str | Path):
    root = Path(root)
    images = root / "images"
    masks = root / "masks"
    pairs = []
    for image_path in sorted(images.glob("*")):
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        mask_path = masks / f"{image_path.stem}.png"
        if mask_path.exists():
            pairs.append((image_path, mask_path))
    return pairs


def create_fixed_split(pairs, output_csv: str | Path, seed: int = 42):
    names = [p[0].name for p in pairs]
    shuffled = names.copy()
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    split_map = {name: "train" for name in shuffled[:n_train]}
    split_map.update({name: "validation" for name in shuffled[n_train:n_train+n_val]})
    split_map.update({name: "test" for name in shuffled[n_train+n_val:]})
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["image", "split", "split_seed"])
        for name in sorted(names): writer.writerow([name, split_map[name], seed])
    return split_map


def read_split(path: str | Path):
    with open(path, newline="", encoding="utf-8") as f:
        return {row["image"]: row["split"] for row in csv.DictReader(f)}


def prepare_pennfudan(source: str | Path, destination: str | Path):
    source, destination = Path(source), Path(destination)
    image_dir = source / "PNGImages"
    mask_dir = source / "PedMasks"
    if not image_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError("Expected PennFudanPed/PNGImages and PennFudanPed/PedMasks.")
    (destination / "images").mkdir(parents=True, exist_ok=True)
    (destination / "masks").mkdir(parents=True, exist_ok=True)
    for image_path in sorted(image_dir.glob("*.png")):
        mask_path = mask_dir / f"{image_path.stem}_mask.png"
        if not mask_path.exists():
            continue
        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None:
            continue
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        binary = (mask > 0).astype(np.uint8) * 255
        cv2.imwrite(str(destination / "images" / image_path.name), image)
        cv2.imwrite(str(destination / "masks" / f"{image_path.stem}.png"), binary)
    pairs = load_pairs(destination)
    create_fixed_split(pairs, destination / "splits_seed42.csv")
    return len(pairs)
