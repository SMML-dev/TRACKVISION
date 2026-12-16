
from __future__ import annotations

import cv2
import pandas as pd
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackvision.dataset import load_pairs, read_split
from trackvision.segmentation import yolo_person_segmentation
from trackvision.metrics import binary_metrics


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DATA_ROOT = ROOT / "data" / "pennfudan"
SPLIT_FILE = DATA_ROOT / "splits_seed42.csv"

BENCHMARK_FILE = ROOT / "outputs" / "segmentation_benchmark.csv"

OUTPUT_DIR = ROOT / "outputs" / "error_analysis"

NUMBER_OF_IMAGES = 5

MODEL_CONFIDENCE = 0.25

# Panel dimensions
PANEL_WIDTH = 640
PANEL_HEIGHT = 420
HEADER_HEIGHT = 45


# ---------------------------------------------------------
# IMAGE UTILITIES
# ---------------------------------------------------------

def resize_and_pad(image, width, height):
    """Resize an image while preserving its aspect ratio."""

    h, w = image.shape[:2]

    scale = min(width / w, height / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    x = (width - new_w) // 2
    y = (height - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    return canvas


def mask_to_bgr(mask):
    """Convert a binary mask into a displayable three-channel image."""

    binary = (mask > 0).astype(np.uint8) * 255

    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def create_error_overlay(image, prediction, ground_truth):
    """
    Green = true positive
    Red   = false positive
    Blue  = false negative
    """

    pred = prediction > 0
    gt = ground_truth > 0

    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    overlay = image.copy()

    # BGR colors
    colors = np.zeros_like(image)

    colors[tp] = (0, 200, 0)       # Green
    colors[fp] = (0, 0, 255)       # Red
    colors[fn] = (255, 0, 0)       # Blue

    active = tp | fp | fn

    overlay[active] = (
        0.45 * image[active] +
        0.55 * colors[active]
    ).astype(np.uint8)

    return overlay


# ---------------------------------------------------------
# FOUR-PANEL VISUALIZATION
# ---------------------------------------------------------

def add_title(panel, title):

    header = np.zeros(
        (HEADER_HEIGHT, PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    cv2.putText(
        header,
        title,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return np.vstack([header, panel])


def create_figure(image, gt, prediction, metrics, filename):

    original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)

    gt_panel = mask_to_bgr(gt)
    pred_panel = mask_to_bgr(prediction)

    overlay = create_error_overlay(image, prediction, gt)

    panels = [
        add_title(
            resize_and_pad(image, PANEL_WIDTH, PANEL_HEIGHT),
            "1. Original image"
        ),

        add_title(
            resize_and_pad(gt_panel, PANEL_WIDTH, PANEL_HEIGHT),
            "2. Ground-truth mask"
        ),

        add_title(
            resize_and_pad(pred_panel, PANEL_WIDTH, PANEL_HEIGHT),
            "3. YOLO predicted mask"
        ),

        add_title(
            resize_and_pad(overlay, PANEL_WIDTH, PANEL_HEIGHT),
            "4. Segmentation error overlay"
        )
    ]

    top = np.hstack([panels[0], panels[1]])
    bottom = np.hstack([panels[2], panels[3]])

    figure = np.vstack([top, bottom])

    # Add metric information
    footer_height = 75

    footer = np.zeros(
        (footer_height, figure.shape[1], 3),
        dtype=np.uint8
    )

    text = (
        f"Dice: {metrics['Dice']:.4f}   "
        f"IoU: {metrics['IoU']:.4f}   "
        f"Hausdorff: {metrics['Hausdorff (px)']:.2f} px"
    )

    cv2.putText(
        footer,
        text,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    figure = np.vstack([figure, footer])

    output_path = OUTPUT_DIR / filename

    cv2.imwrite(str(output_path), figure)

    return output_path


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TRACKVISION - VISUAL ERROR ANALYSIS")
    print("=" * 65)

    # Load benchmark results
    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark results not found: {BENCHMARK_FILE}"
        )

    benchmark = pd.read_csv(BENCHMARK_FILE)

    # Use raw YOLO results to select the five most difficult images
    raw_yolo = benchmark[
        (benchmark["method"] == "YOLO11n-seg (person)") &
        (benchmark["preprocessing"] == "raw")
    ].copy()

    if raw_yolo.empty:
        raise RuntimeError("No raw YOLO benchmark results found.")

    worst_images = (
        raw_yolo
        .sort_values("Dice", ascending=True)
        .head(NUMBER_OF_IMAGES)
    )

    print("\nSelected difficult images:")
    print(
        worst_images[
            ["image", "Dice", "IoU", "Hausdorff (px)"]
        ].to_string(index=False)
    )

    # Load fixed test split
    pairs = load_pairs(DATA_ROOT)
    split_map = read_split(SPLIT_FILE)

    test_pairs = {
        image_path.name: (image_path, mask_path)
        for image_path, mask_path in pairs
        if split_map.get(image_path.name) == "test"
    }

    results = []

    print("\nGenerating visualizations...\n")

    for index, (_, row) in enumerate(worst_images.iterrows(), start=1):

        image_name = row["image"]

        if image_name not in test_pairs:
            print(f"WARNING: {image_name} not found in test split.")
            continue

        image_path, mask_path = test_pairs[image_name]

        image = cv2.imread(str(image_path))
        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or gt is None:
            print(f"WARNING: Could not read {image_name}.")
            continue

        gt = (gt > 0).astype(np.uint8) * 255

        # Use exactly the benchmark's YOLO segmentation function
        prediction = yolo_person_segmentation(
            image,
            model_name="yolo11n-seg.pt",
            conf=MODEL_CONFIDENCE
        )

        metrics = binary_metrics(prediction, gt)

        output_name = (
            f"{index:02d}_{Path(image_name).stem}_error_analysis.png"
        )

        output_path = create_figure(
            image,
            gt,
            prediction,
            metrics,
            output_name
        )

        results.append({
            "image": image_name,
            "Dice": metrics["Dice"],
            "IoU": metrics["IoU"],
            "Hausdorff (px)": metrics["Hausdorff (px)"],
            "visualization": output_name
        })

        print(f"[{index}/{NUMBER_OF_IMAGES}] Saved: {output_path.name}")

    if not results:
        raise RuntimeError("No visualizations were generated.")

    # Export selected-image metrics
    results_df = pd.DataFrame(results)

    csv_path = OUTPUT_DIR / "error_analysis_metrics.csv"

    results_df.to_csv(csv_path, index=False)

    # Create a contact sheet
    images = []

    for filename in results_df["visualization"]:

        path = OUTPUT_DIR / filename

        visual = cv2.imread(str(path))

        if visual is not None:
            images.append(visual)

    if images:

        contact = np.vstack(images)

        contact_path = OUTPUT_DIR / "error_analysis_contact_sheet.png"

        cv2.imwrite(str(contact_path), contact)

    print("\n" + "=" * 65)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nGenerated files:")
    print(f"Visualizations: {OUTPUT_DIR}")
    print(f"Metrics CSV: {csv_path}")

    if images:
        print(f"Contact sheet: {contact_path}")

    print("\nFinal metrics:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
