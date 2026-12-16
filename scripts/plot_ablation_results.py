
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "ablation_study" / "ablation_summary.csv"
OUTPUT = ROOT / "outputs" / "ablation_study" / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "Otsu",
    "Watershed",
    "K-means",
    "YOLO11n-seg (person)"
]

VARIANTS = [
    "raw",
    "median",
    "clahe",
    "unsharp",
    "full_pipeline"
]

METRICS = [
    ("Dice_mean", "Dice coefficient", "Higher is better"),
    ("IoU_mean", "Intersection over Union", "Higher is better"),
    ("Hausdorff_mean", "Hausdorff distance (pixels)", "Lower is better")
]


def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT)

    for method in METHODS:

        subset = df[df["method"] == method].copy()

        subset["preprocessing"] = pd.Categorical(
            subset["preprocessing"],
            categories=VARIANTS,
            ordered=True
        )

        subset = subset.sort_values("preprocessing")

        if subset.empty:
            print(f"Skipping {method}: no data.")
            continue

        fig, axes = plt.subplots(1, 3, figsize=(17, 5))

        for ax, (column, title, direction) in zip(axes, METRICS):

            ax.plot(
                subset["preprocessing"].astype(str),
                subset[column],
                marker="o",
                linewidth=2
            )

            ax.set_title(title, fontsize=12)
            ax.set_xlabel("Preprocessing configuration")
            ax.set_ylabel(title)
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, alpha=0.3)

            ax.text(
                0.5, -0.32,
                direction,
                transform=ax.transAxes,
                ha="center",
                fontsize=9
            )

        fig.suptitle(
            f"TRACKVISION Ablation Study — {method}",
            fontsize=15,
            fontweight="bold"
        )

        fig.tight_layout()

        safe_name = (
            method.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )

        output_path = OUTPUT / f"ablation_{safe_name}.png"

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {output_path}")

    print("\nAll ablation figures generated successfully.")


if __name__ == "__main__":
    main()
