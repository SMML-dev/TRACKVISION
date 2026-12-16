
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "segmentation_benchmark.csv"
OUTPUT_DIR = ROOT / "outputs" / "ablation_study"

EXPECTED_SEEDS = {"11", "22", "33"}
METRICS = ["Dice", "IoU", "Hausdorff (px)"]


def main():
    print("=" * 65)
    print("TRACKVISION - K-MEANS SEED STABILITY ANALYSIS")
    print("=" * 65)

    if not INPUT.exists():
        raise FileNotFoundError(f"Missing benchmark CSV: {INPUT}")

    df = pd.read_csv(INPUT)

    required = {
        "image", "split", "preprocessing",
        "method", "seed", *METRICS
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Only the fixed test split and K-means results.
    data = df[
        (df["split"] == "test") &
        (df["method"] == "K-means")
    ].copy()

    data["seed"] = data["seed"].astype(str)

    available_seeds = set(data["seed"].unique())

    if not EXPECTED_SEEDS.issubset(available_seeds):
        raise ValueError(
            f"Expected seeds {EXPECTED_SEEDS}, "
            f"but found {available_seeds}"
        )

    # Calculate results separately for every seed
    # and preprocessing configuration.
    summary = (
        data.groupby(["preprocessing", "seed"])
        .agg(
            images=("image", "nunique"),
            Dice_mean=("Dice", "mean"),
            Dice_std=("Dice", "std"),
            IoU_mean=("IoU", "mean"),
            IoU_std=("IoU", "std"),
            Hausdorff_mean=("Hausdorff (px)", "mean"),
            Hausdorff_std=("Hausdorff (px)", "std"),
        )
        .reset_index()
    )

    # Check that every seed uses all 27 test images.
    incomplete = summary[summary["images"] != 27]

    if not incomplete.empty:
        raise ValueError(
            "Some seed/configuration combinations "
            "do not contain all 27 test images."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "kmeans_seed_stability.csv"
    report_path = OUTPUT_DIR / "kmeans_seed_stability_report.txt"

    summary.to_csv(csv_path, index=False)

    # Calculate the range between seed-level means.
    stability = (
        summary.groupby("preprocessing")
        .agg(
            Dice_seed_min=("Dice_mean", "min"),
            Dice_seed_max=("Dice_mean", "max"),
            Dice_seed_range=("Dice_mean", lambda x: x.max() - x.min()),
            IoU_seed_min=("IoU_mean", "min"),
            IoU_seed_max=("IoU_mean", "max"),
            IoU_seed_range=("IoU_mean", lambda x: x.max() - x.min()),
            Hausdorff_seed_min=("Hausdorff_mean", "min"),
            Hausdorff_seed_max=("Hausdorff_mean", "max"),
            Hausdorff_seed_range=("Hausdorff_mean", lambda x: x.max() - x.min()),
        )
        .reset_index()
    )

    stability_path = OUTPUT_DIR / "kmeans_seed_ranges.csv"
    stability.to_csv(stability_path, index=False)

    with report_path.open("w", encoding="utf-8") as f:
        f.write("TRACKVISION - K-MEANS SEED STABILITY ANALYSIS\n")
        f.write("=" * 65 + "\n\n")

        f.write("Experimental design:\n")
        f.write("- Fixed Penn-Fudan test split, seed 42.\n")
        f.write("- 27 test images.\n")
        f.write("- K-means random seeds: 11, 22 and 33.\n")
        f.write("- Five preprocessing configurations.\n")
        f.write("- No new model inference was performed.\n\n")

        f.write("Seed-specific results:\n")
        f.write(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

        f.write("\n\nBetween-seed ranges:\n")
        f.write(stability.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

        f.write("\n\nInterpretation:\n")
        f.write(
            "The seed ranges describe variation in the mean test-set "
            "metrics caused by changing the K-means random seed. "
            "They are descriptive stability measurements, not "
            "confidence intervals or statistical significance tests.\n"
        )

    print("\nSEED-SPECIFIC RESULTS")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nBETWEEN-SEED RANGES")
    print(stability.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nGenerated files:")
    print(csv_path)
    print(stability_path)
    print(report_path)


if __name__ == "__main__":
    main()
