
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "segmentation_benchmark.csv"
OUTPUT_DIR = ROOT / "outputs" / "ablation_study"

METRICS = ["Dice", "IoU", "Hausdorff (px)"]

VARIANTS = [
    "raw",
    "median",
    "clahe",
    "unsharp",
    "full_pipeline"
]

METHODS = [
    "Otsu",
    "Watershed",
    "K-means",
    "YOLO11n-seg (person)"
]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TRACKVISION - QUANTITATIVE ABLATION STUDY")
    print("=" * 65)

    if not INPUT.exists():
        raise FileNotFoundError(f"Missing benchmark file: {INPUT}")

    df = pd.read_csv(INPUT)

    required = {
        "image", "split", "preprocessing",
        "method", "seed", *METRICS
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    # Only use the fixed test split.
    df = df[df["split"] == "test"].copy()

    df = df[
        df["preprocessing"].isin(VARIANTS) &
        df["method"].isin(METHODS)
    ]

    # Average K-means seeds within each image and configuration.
    # This leaves one observation per image/method/configuration.
    paired = (
        df.groupby(
            ["image", "method", "preprocessing"],
            as_index=False
        )[METRICS]
        .mean()
    )

    print(f"\nTest images: {paired['image'].nunique()}")
    print(f"Methods: {paired['method'].nunique()}")
    print(f"Preprocessing configurations: {paired['preprocessing'].nunique()}")

    # Check completeness.
    counts = paired.groupby(
        ["method", "preprocessing"]
    )["image"].nunique()

    print("\nNumber of images per method/configuration:")
    print(counts.to_string())

    if (counts != 27).any():
        print(
            "\nWARNING: Some method/configuration combinations "
            "do not contain all 27 test images."
        )

    per_image_rows = []
    summary_rows = []

    for method in METHODS:

        method_data = paired[paired["method"] == method]

        baseline = method_data[
            method_data["preprocessing"] == "raw"
        ].set_index("image")

        for variant in VARIANTS:

            current = method_data[
                method_data["preprocessing"] == variant
            ].set_index("image")

            common = baseline.index.intersection(current.index)

            if len(common) == 0:
                print(f"WARNING: No paired images for {method}, {variant}")
                continue

            raw = baseline.loc[common]
            new = current.loc[common]

            dice_delta = new["Dice"] - raw["Dice"]
            iou_delta = new["IoU"] - raw["IoU"]

            # Positive Hausdorff improvement means the distance decreased.
            hausdorff_improvement = (
                raw["Hausdorff (px)"] - new["Hausdorff (px)"]
            )

            for image in common:

                per_image_rows.append({
                    "image": image,
                    "method": method,
                    "preprocessing": variant,
                    "Dice": new.loc[image, "Dice"],
                    "IoU": new.loc[image, "IoU"],
                    "Hausdorff (px)": new.loc[image, "Hausdorff (px)"],
                    "Dice_change": new.loc[image, "Dice"] - raw.loc[image, "Dice"],
                    "IoU_change": new.loc[image, "IoU"] - raw.loc[image, "IoU"],
                    "Hausdorff_improvement_px":
                        raw.loc[image, "Hausdorff (px)"]
                        - new.loc[image, "Hausdorff (px)"]
                })

            def relative_change(delta, original):
                denominator = original.mean()
                if denominator == 0:
                    return np.nan
                return 100.0 * delta.mean() / abs(denominator)

            summary_rows.append({
                "method": method,
                "preprocessing": variant,
                "images": len(common),

                "Dice_mean": new["Dice"].mean(),
                "Dice_std": new["Dice"].std(),
                "Dice_change_vs_raw": dice_delta.mean(),
                "Dice_median_change": dice_delta.median(),
                "Dice_change_percent": relative_change(dice_delta, raw["Dice"]),

                "IoU_mean": new["IoU"].mean(),
                "IoU_std": new["IoU"].std(),
                "IoU_change_vs_raw": iou_delta.mean(),
                "IoU_median_change": iou_delta.median(),
                "IoU_change_percent": relative_change(iou_delta, raw["IoU"]),

                "Hausdorff_mean": new["Hausdorff (px)"].mean(),
                "Hausdorff_std": new["Hausdorff (px)"].std(),
                "Hausdorff_improvement_px": hausdorff_improvement.mean(),
                "Hausdorff_median_improvement_px":
                    hausdorff_improvement.median(),
                "Hausdorff_improvement_percent":
                    relative_change(hausdorff_improvement, raw["Hausdorff (px)"])
            })

    summary = pd.DataFrame(summary_rows)
    per_image = pd.DataFrame(per_image_rows)

    summary_path = OUTPUT_DIR / "ablation_summary.csv"
    per_image_path = OUTPUT_DIR / "ablation_per_image.csv"
    report_path = OUTPUT_DIR / "ablation_report.txt"

    summary.to_csv(summary_path, index=False)
    per_image.to_csv(per_image_path, index=False)

    # Human-readable report.
    with report_path.open("w", encoding="utf-8") as f:

        f.write("TRACKVISION - ABLATION STUDY\n")
        f.write("=" * 65 + "\n\n")

        f.write("Experimental design:\n")
        f.write("- Fixed Penn-Fudan test split, seed 42.\n")
        f.write("- Original images are the baseline.\n")
        f.write("- One preprocessing technique is changed at a time.\n")
        f.write("- Full pipeline combines median, CLAHE and unsharp masking.\n")
        f.write("- K-means results are averaged across seeds 11, 22 and 33.\n")
        f.write("- Differences are paired by image.\n\n")

        f.write("Metric interpretation:\n")
        f.write("- Dice and IoU: higher is better.\n")
        f.write("- Hausdorff: lower is better.\n")
        f.write("- Positive Dice/IoU changes indicate improvement.\n")
        f.write("- Positive Hausdorff improvement indicates reduction.\n\n")

        for method in METHODS:

            subset = summary[summary["method"] == method]

            f.write("\n" + "=" * 65 + "\n")
            f.write(f"METHOD: {method}\n")
            f.write("=" * 65 + "\n")

            if subset.empty:
                f.write("No results available.\n")
                continue

            columns = [
                "preprocessing",
                "Dice_mean",
                "Dice_change_vs_raw",
                "IoU_mean",
                "IoU_change_vs_raw",
                "Hausdorff_mean",
                "Hausdorff_improvement_px"
            ]

            f.write(
                subset[columns].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.5f}"
                )
            )
            f.write("\n")

    print("\n" + "=" * 65)
    print("ABLATION RESULTS")
    print("=" * 65)

    for method in METHODS:

        subset = summary[summary["method"] == method]

        print(f"\n{method}")
        print("-" * 65)

        if not subset.empty:
            print(
                subset[
                    [
                        "preprocessing",
                        "Dice_mean",
                        "Dice_change_vs_raw",
                        "IoU_mean",
                        "IoU_change_vs_raw",
                        "Hausdorff_mean",
                        "Hausdorff_improvement_px"
                    ]
                ].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.4f}"
                )
            )

    print("\n" + "=" * 65)
    print("ABLATION STUDY COMPLETED")
    print("=" * 65)

    print(f"\nSummary CSV: {summary_path}")
    print(f"Per-image CSV: {per_image_path}")
    print(f"Text report: {report_path}")


if __name__ == "__main__":
    main()
