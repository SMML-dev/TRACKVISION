# TRACKVISION

**Real-time multi-person detection, segmentation and tracking with computer vision**

TRACKVISION is a computer vision research and engineering prototype that combines classical image processing, pedestrian segmentation, multi-object tracking, and experimental evaluation.

The project includes a Streamlit application for video analysis, classical and deep-learning segmentation comparisons, reproducible Penn-Fudan experiments, and visual error analysis.

## Research question

**How do classical image-enhancement techniques affect pedestrian segmentation and tracking under challenging conditions?**

A secondary engineering investigation compares ByteTrack and BoT-SORT under identical video-processing settings. This is a diagnostic comparison, not a formal tracking benchmark.

## 1. Project objectives

The project aims to:

- Apply image-processing operations before deep-learning inference.
- Compare classical segmentation methods with pretrained deep-learning segmentation.
- Track multiple pedestrians across video frames.
- Visualize segmentation masks, bounding boxes, track IDs, and trajectories.
- Evaluate segmentation using reference masks and quantitative metrics.
- Investigate the effect of preprocessing choices through ablation and seed-stability experiments.
- Provide a reproducible implementation that can be installed and executed from GitHub.

## 2. Implemented pipeline

### 2.1 Image preprocessing

The system includes:

- **Median filtering:** reduces image noise while preserving many edges.
- **CLAHE:** improves local contrast, particularly in areas with uneven illumination.
- **Unsharp masking:** enhances image details and edges.
- **FFT Gaussian low-pass filtering:** an optional frequency-domain smoothing operation.

The benchmark compares five configurations:

1. Raw image.
2. Median filtering.
3. CLAHE.
4. Unsharp masking.
5. Complete preprocessing pipeline.

### 2.2 Segmentation

Four segmentation approaches are evaluated:

| Method | Category | Description |
|---|---|---|
| Otsu | Classical | Automatic threshold selection |
| Watershed | Classical | Marker-controlled region segmentation |
| K-means | Classical | LAB colour-space clustering |
| YOLO11n-seg | Deep learning | Pretrained pedestrian instance segmentation |

YOLO11n-seg uses pretrained weights. It is not fine-tuned on the Penn-Fudan dataset in this project.

### 2.3 Multi-object tracking

The video application supports:

- ByteTrack.
- BoT-SORT.
- Bounding-box visualization.
- Segmentation-mask visualization.
- Temporary track IDs.
- Image-plane trajectory visualization.
- Annotated video export.
- Per-frame CSV output.

Track IDs represent tracked objects within a video. They do not identify real-world individuals.

### 2.4 Evaluation

Segmentation is evaluated using:

- **Dice coefficient:** higher is better.
- **Intersection over Union (IoU):** higher is better.
- **Hausdorff distance:** lower is better.

The Hausdorff implementation should be interpreted as a symmetric foreground-set distance approximation, not necessarily a boundary-only Hausdorff metric.

Tracking comparisons report diagnostic information such as processing speed and track-length behaviour. The project does not claim formal IDF1, MOTA, or HOTA results because it does not evaluate against labelled tracking ground truth.

## 3. Installation on Windows

Use Python 3.11.

Open PowerShell in the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Launch the application

```powershell
python -m streamlit run app.py
```

The application provides workspaces for video tracking, segmentation comparison, image processing, and research inspection.

For video tracking:

1. Open **Video tracking**.
2. Upload an MP4, MOV, or AVI video.
3. Select ByteTrack or BoT-SORT.
4. Configure the available preprocessing options.
5. Start TRACKVISION.
6. Inspect the annotated video and exported results.

The first inference may download the pretrained YOLO11n-seg model automatically.

A GPU is recommended, but CPU execution is possible with reduced video resolution and frame limits.

## 5. Penn-Fudan dataset preparation

The project uses the Penn-Fudan pedestrian dataset for segmentation evaluation.

The dataset contains pedestrian images and corresponding instance masks. During preparation, the instance masks are converted into binary foreground masks:

- White pixels represent pedestrian foreground.
- Black pixels represent background.

This conversion evaluates pedestrian foreground segmentation rather than separate pedestrian instance identities.

Download and prepare the dataset using:

```powershell
python scripts/download_pennfudan.py
```

The expected original dataset structure is:

```text
PennFudanPed/
â”œâ”€â”€ PNGImages/
â””â”€â”€ PedMasks/
```

The preparation process creates the standardized dataset and a fixed split manifest.

### Dataset split

| Subset | Images | Proportion |
|---|---:|---:|
| Training | 118 | 70% |
| Validation | 25 | 15% |
| Test | 27 | 15% |
| **Total** | **170** | **100%** |

The split is generated using random seed 42 and saved as:

```text
data/pennfudan/splits_seed42.csv
```

This manifest must remain unchanged when reproducing the reported experiments. Do not regenerate the split between runs.

See `docs/dataset_card.md` for the dataset description and mask-preparation details.

## 6. Reproducing the experiments

Run the following commands from the project root with the virtual environment activated.

### 6.1 Segmentation benchmark

```powershell
python scripts/benchmark_segmentation.py --split test --seeds 11,22,33
```

The benchmark evaluates the five preprocessing configurations and the four segmentation approaches on the fixed test set.

A faster smoke test is available:

```powershell
python scripts/benchmark_segmentation.py --split test --max-images 3 --skip-deep
```

The `--skip-deep` option skips YOLO inference.

Main outputs:

```text
outputs/
â”œâ”€â”€ segmentation_benchmark.csv
â””â”€â”€ segmentation_benchmark_summary.csv
```

The per-image CSV contains individual measurements. The summary CSV contains aggregated results.

### 6.2 Preprocessing ablation study

```powershell
python scripts/run_ablation_study.py
```

This experiment investigates how each preprocessing configuration affects the segmentation methods.

It compares:

- Raw images.
- Median filtering.
- CLAHE.
- Unsharp masking.
- The complete preprocessing pipeline.

Main outputs:

```text
outputs/ablation_study/
â”œâ”€â”€ ablation_summary.csv
â”œâ”€â”€ ablation_per_image.csv
â””â”€â”€ ablation_report.txt
```

Generate the ablation figures:

```powershell
python scripts/plot_ablation_results.py
```

Figures are saved under:

```text
outputs/ablation_study/figures/
```

### 6.3 K-means seed-stability analysis

K-means uses random initialization, so its results may change depending on the random seed.

To investigate this, the benchmark evaluates three seeds:

- 11
- 22
- 33

Run:

```powershell
python scripts/analyze_seed_stability.py
```

The analysis compares the mean Dice, IoU, and Hausdorff distance obtained with each seed across the five preprocessing configurations.

Outputs:

```text
outputs/ablation_study/
â”œâ”€â”€ kmeans_seed_stability.csv
â”œâ”€â”€ kmeans_seed_ranges.csv
â””â”€â”€ kmeans_seed_stability_report.txt
```

The seed-stability experiment evaluates three K-means initializations on the same 27 test images. It does not represent three independent dataset splits or three repeated runs of every segmentation method.

### 6.4 Visual error analysis

```powershell
python scripts/visualize_error_analysis.py
```

This script generates visual examples of segmentation performance and identifies difficult test images.

Outputs include:

- Individual error-analysis figures.
- A contact sheet.
- Per-image evaluation metrics.

Results are saved in:

```text
outputs/error_analysis/
```

## 7. Main research experiments

| Experiment | Controlled comparison | Evaluation |
|---|---|---|
| Preprocessing ablation | Raw vs. median vs. CLAHE vs. unsharp vs. complete pipeline | Dice, IoU, Hausdorff |
| Classical segmentation | Otsu vs. Watershed vs. K-means | Dice, IoU, Hausdorff |
| Deep vs. classical segmentation | YOLO11n-seg vs. classical methods | Dice, IoU, Hausdorff |
| K-means seed stability | Seeds 11, 22, 33 | Variation in mean metrics |
| Visual error analysis | Better-performing and difficult examples | Qualitative inspection and per-image metrics |
| Tracker comparison | ByteTrack vs. BoT-SORT | Speed and track diagnostics |

The segmentation benchmark uses the same fixed test images and reference masks for the compared methods.

The tracker comparison uses identical video and inference settings to make the comparison more controlled. However, without labelled tracking ground truth, its results must be interpreted as diagnostic rather than formal benchmark performance.

## 8. Comparing ByteTrack and BoT-SORT

To compare both trackers on the same video:

```powershell
python scripts/compare_trackers.py --video "C:\path\to\pedestrians.mp4" --max-frames 600
```

The script runs both trackers using the same pretrained model, input video, confidence setting, resolution, and preprocessing pipeline.

It produces diagnostic CSV data and annotated videos under:

```text
outputs/tracker_comparison/
```

For formal tracking evaluation, use a labelled multi-object tracking dataset and an evaluation framework such as TrackEval.

## 9. Optional webcam tracking

```powershell
python scripts/webcam_tracking.py --tracker bytetrack.yaml --median --clahe --sharpen
```

Press **Q** to stop.

To select BoT-SORT:

```powershell
python scripts/webcam_tracking.py --tracker botsort.yaml --median --clahe --sharpen
```

## 10. Project structure

```text
TRACKVISION/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â”‚
â”œâ”€â”€ trackvision/
â”‚   â”œâ”€â”€ processing.py
â”‚   â”œâ”€â”€ segmentation.py
â”‚   â”œâ”€â”€ metrics.py
â”‚   â”œâ”€â”€ tracking.py
â”‚   â””â”€â”€ dataset.py
â”‚
â”œâ”€â”€ scripts/
â”‚   â”œâ”€â”€ download_pennfudan.py
â”‚   â”œâ”€â”€ benchmark_segmentation.py
â”‚   â”œâ”€â”€ run_ablation_study.py
â”‚   â”œâ”€â”€ plot_ablation_results.py
â”‚   â”œâ”€â”€ analyze_seed_stability.py
â”‚   â”œâ”€â”€ visualize_error_analysis.py
â”‚   â”œâ”€â”€ compare_trackers.py
â”‚   â””â”€â”€ webcam_tracking.py
â”‚
â”œâ”€â”€ docs/
â”‚   â”œâ”€â”€ course_alignment.md
â”‚   â”œâ”€â”€ research_proposal.md
â”‚   â”œâ”€â”€ dataset_card.md
â”‚   â””â”€â”€ defense_notes.md
â”‚
â”œâ”€â”€ data/
â”‚   â””â”€â”€ pennfudan/
â”‚       â””â”€â”€ splits_seed42.csv
â”‚
â””â”€â”€ outputs/
    â”œâ”€â”€ segmentation_benchmark.csv
    â”œâ”€â”€ segmentation_benchmark_summary.csv
    â”œâ”€â”€ ablation_study/
    â””â”€â”€ error_analysis/
```

Generated files and locally downloaded datasets may not all be present in a fresh clone. The README and `.gitignore` explain which artifacts are intended to be version-controlled.

## 11. Limitations

The following limitations are important when interpreting the results:

1. **Pretrained deep-learning model:** YOLO11n-seg uses pretrained general-purpose weights and is not fine-tuned on Penn-Fudan.
2. **Small evaluation dataset:** Penn-Fudan contains 170 images and is not a comprehensive pedestrian or crowd benchmark.
3. **Binary mask conversion:** original instance masks are converted into a single binary foreground mask, so individual pedestrian instance separation is not evaluated by the Dice and IoU benchmark.
4. **Classical segmentation limitations:** Otsu, Watershed, and K-means use generic segmentation heuristics and may include background regions or miss parts of pedestrians.
5. **Tracking evaluation:** ByteTrack and BoT-SORT are compared diagnostically, not using formal labelled tracking metrics.
6. **Temporary track IDs:** IDs are assigned by the tracking algorithm within a video and do not identify real-world people.
7. **Image-plane measurements:** trajectory measurements are in pixels or pixels per second, not physical distances, unless camera calibration is performed.
8. **Generalization:** results on this dataset do not establish performance in every real-world environment.
9. **No predictive claims:** TRACKVISION does not perform facial recognition, medical prediction, or behavioural prediction.

## 12. Reproducibility and GitHub

Public repository:

https://github.com/SMML-dev/TRACKVISION

The repository includes the implementation, fixed split manifest, benchmark scripts, and selected experiment results.

The reproducibility workflow uses:

- Python 3.11.
- A fixed Penn-Fudan split generated with seed 42.
- Three K-means random seeds: 11, 22, and 33.
- Consistent test images and reference masks.
- Version-controlled experiment scripts and selected results.

To reproduce the installation from a clean clone:

```powershell
git clone https://github.com/SMML-dev/TRACKVISION.git
cd TRACKVISION

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python -m streamlit run app.py
```

Do not commit virtual environments, downloaded model weights, raw datasets, or private videos.

## 13. References

1. Pizer, S. M., et al. (1987). *Adaptive histogram equalization and its variations.* DOI: https://doi.org/10.1016/S0734-189X(87)80186-X
2. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms.* DOI: https://doi.org/10.1109/TSMC.1979.4310076
3. Zhang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV. https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf
4. Aharon, N., et al. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.* https://arxiv.org/abs/2206.14651
5. Ultralytics. *YOLO11 Documentation.* https://docs.ultralytics.com/models/yolo11
6. PyTorch. *TorchVision Object Detection Finetuning Tutorial â€” Penn-Fudan Dataset.* https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html

**Licensing:** Review the current Ultralytics software and model licensing terms before redistributing the software or using it commercially.

---

**TRACKVISION â€” Computer Vision and Image Processing Project**
