from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trackvision.dataset import load_pairs, read_split
from trackvision.processing import preprocess
from trackvision.segmentation import otsu_segmentation, kmeans_segmentation, watershed_segmentation, yolo_person_segmentation
from trackvision.metrics import binary_metrics

PREPROCESS_VARIANTS = {
    "raw": [],
    "median": ["Median denoising"],
    "clahe": ["CLAHE"],
    "unsharp": ["Unsharp masking"],
    "full_pipeline": ["Median denoising", "CLAHE", "Unsharp masking"],
}


def main():
    parser = argparse.ArgumentParser(description="Reproducible segmentation benchmark on Penn-Fudan.")
    parser.add_argument("--data", default=str(ROOT / "data" / "pennfudan"))
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--max-images", type=int, default=0, help="0 means all samples in the selected split")
    parser.add_argument("--seeds", default="11,22,33")
    parser.add_argument("--skip-deep", action="store_true", help="Skip YOLO segmentation if model download is unavailable")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "segmentation_benchmark.csv"))
    args = parser.parse_args()
    data_root = Path(args.data)
    pairs = load_pairs(data_root)
    split_file = data_root / "splits_seed42.csv"
    if not split_file.exists():
        raise FileNotFoundError("No fixed split manifest. Run python scripts/download_pennfudan.py first.")
    split_map = read_split(split_file)
    pairs = [(ip, mp) for ip, mp in pairs if split_map.get(ip.name) == args.split]
    if args.max_images > 0:
        pairs = pairs[:args.max_images]
    if not pairs:
        raise RuntimeError(f"No image/mask pairs found for split={args.split}.")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows = []
    methods = [("Otsu", otsu_segmentation), ("Watershed", watershed_segmentation)]
    for idx, (image_path, mask_path) in enumerate(pairs, start=1):
        image = cv2.imread(str(image_path))
        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or gt is None:
            continue
        gt = (gt > 0).astype(np.uint8) * 255
        for variant, steps in PREPROCESS_VARIANTS.items():
            processed = preprocess(image, steps)
            for method_name, method in methods:
                pred = method(processed)
                rows.append({"image": image_path.name, "split": args.split, "preprocessing": variant,
                             "method": method_name, "seed": "fixed", **binary_metrics(pred, gt)})
            for seed in seeds:
                pred = kmeans_segmentation(processed, seed=seed)
                rows.append({"image": image_path.name, "split": args.split, "preprocessing": variant,
                             "method": "K-means", "seed": seed, **binary_metrics(pred, gt)})
            if not args.skip_deep:
                try:
                    pred = yolo_person_segmentation(processed)
                    rows.append({"image": image_path.name, "split": args.split, "preprocessing": variant,
                                 "method": "YOLO11n-seg (person)", "seed": "fixed", **binary_metrics(pred, gt)})
                except Exception as exc:
                    print(f"Deep model unavailable for {image_path.name}: {exc}")
                    args.skip_deep = True
        print(f"[{idx}/{len(pairs)}] {image_path.name}")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    if rows:
        summary = pd.DataFrame(rows).groupby(["preprocessing", "method"], dropna=False)[["Dice", "IoU", "Hausdorff (px)"]].mean().reset_index()
        summary_path = out.with_name(out.stem + "_summary.csv")
        summary.to_csv(summary_path, index=False)
        print("\nMEAN TEST RESULTS")
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"\nPer-image results: {out}\nSummary: {summary_path}")

if __name__ == "__main__": main()
