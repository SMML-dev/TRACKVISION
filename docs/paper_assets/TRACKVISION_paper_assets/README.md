# TRACKVISION paper assets

This package contains paper-ready quantitative figures and tables derived from the actual experiment values supplied for the 27-image Penn-Fudan test split.

## Files
- `figures/ablation_*.png`: Dice, IoU and approximate symmetric Hausdorff across the five preprocessing configurations, one figure per method.
- `figures/kmeans_seed_stability.png`: observed ranges across K-means seeds 11, 22 and 33.
- `tables/ablation_results.csv`: full 20-row numerical ablation table.
- `tables/kmeans_seed_stability.csv`: seed ranges.
- `tables/lowest_yolo_raw_dice_cases.csv`: five lowest raw YOLO Dice cases.
- `tables/paper_tables.md`: Markdown tables ready to paste into the paper.
- `results_analysis.md`: results interpretation, discussion, limitations and conclusion.
- `scripts/create_preprocessing_figure.py`: creates an authentic before/after panel from your local Penn-Fudan images using the project's own `trackvision.processing.preprocess` implementation.

## Generate the actual before/after image panel on Windows

From `C:\Projects\TRACKVISION` with the project virtual environment activated:

```powershell
python scripts/create_preprocessing_figure.py --image FudanPed00029.png
```

The script uses the exact project preprocessing functions and settings (median 3x3, CLAHE defaults, unsharp masking defaults) and writes the panel to `outputs/paper_figures/`. The image is included in the fixed test split only if the manifest says `test`; the script prints the split in the figure title.

## Important reporting notes
- The results are descriptive means on 27 test images.
- Three seeds are only for K-means initialisation sensitivity.
- Dice/IoU evaluate binary foreground masks, not individual pedestrian instances.
- Tracking is a qualitative engineering demonstration, not a formal MOT benchmark.
- Do not attribute visual failure causes without inspecting the corresponding error-analysis images.
