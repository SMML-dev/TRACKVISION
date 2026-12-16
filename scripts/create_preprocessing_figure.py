from pathlib import Path
import argparse
import sys
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackvision.dataset import load_pairs, read_split
from trackvision.processing import preprocess

VARIANTS = {
    "Original": [],
    "Median 3x3": ["Median denoising"],
    "CLAHE": ["CLAHE"],
    "Unsharp masking": ["Unsharp masking"],
    "Combined pipeline": ["Median denoising", "CLAHE", "Unsharp masking"],
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="FudanPed00029.png",
                        help="Penn-Fudan image filename; defaults to a difficult YOLO raw case")
    args = parser.parse_args()

    data_root = ROOT / "data" / "pennfudan"
    pairs = load_pairs(data_root)
    split = read_split(data_root / "splits_seed42.csv")
    lookup = {ip.name: (ip, mp) for ip, mp in pairs}
    if args.image not in lookup:
        raise FileNotFoundError(f"{args.image} not found under {data_root / 'images'}")
    image_path, mask_path = lookup[args.image]
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read {image_path}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (label, steps) in zip(axes.flat[:5], VARIANTS.items()):
        shown = image if not steps else preprocess(image, steps)
        ax.imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
        ax.set_title(label)
        ax.axis("off")

    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    axes.flat[5].imshow(gt, cmap="gray", vmin=0, vmax=255)
    axes.flat[5].set_title("Binary ground-truth mask")
    axes.flat[5].axis("off")

    fig.suptitle(f"Preprocessing comparison — {args.image} (split: {split.get(args.image, 'unknown')})")
    fig.tight_layout()
    out = ROOT / "outputs" / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"preprocessing_before_after_{Path(args.image).stem}.png"
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {target}")

if __name__ == "__main__":
    main()
