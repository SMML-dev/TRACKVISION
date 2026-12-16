# TRACKVISION

**A real-time pedestrian segmentation and multi-object tracking prototype with classical image-processing baselines.**

This project is structured to respect the course requirement that image-processing operations be demonstrated **before** object detection / segmentation / classification. It includes a usable video application, segmentation comparisons and a reproducible benchmark workflow.

## Research question

**How do classical image-enhancement operations affect pedestrian segmentation quality and multi-object tracking performance under changing illumination and partial occlusion?**

## What is implemented

1. **Image processing before inference:** median spatial denoising, CLAHE local contrast enhancement, unsharp masking, and optional FFT Gaussian low-pass filtering.
2. **Segmentation:** classical Otsu thresholding, marker-controlled watershed, an additional LAB K-means baseline, and pretrained YOLO11n-seg person masks.
3. **Tracking:** YOLO11n-seg detections/masks with either ByteTrack or BoT-SORT; track IDs, bounding boxes, masks and image-plane trajectories are overlaid on output video.
4. **Evaluation:** Dice, IoU and symmetric Hausdorff distance in pixels when a ground-truth mask is provided. Image statistics are available for preprocessing ablation.
5. **Reproducibility:** Penn-Fudan pedestrian data preparation, fixed 70/15/15 split manifest (seed 42), and three K-means seeds (11, 22, 33) in the benchmark script.

> Important: the classical segmentation methods use automatic foreground heuristics and are baselines, not guaranteed human masks. Their limitations must be discussed. No metric is reported without a reference mask. No tracking benchmark score is claimed unless evaluated against labelled tracking ground truth.

## 1. Install on Windows (PowerShell)

Use **Python 3.11** (recommended for broad PyTorch/Ultralytics compatibility). From this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Launch the application

```powershell
streamlit run app.py
```

Choose **Video tracking**, upload an MP4/MOV/AVI, select ByteTrack or BoT-SORT, keep the default preprocessing steps enabled, and click **Start TRACKVISION**. The first run downloads `yolo11n-seg.pt` automatically. The application exports an annotated MP4 and a per-frame detections/trajectory CSV.

For a quick demonstration, use a short street/pedestrian video (20–60 seconds) at 720p or lower. A GPU is recommended but not required; lower the maximum width and frame limit on CPU.

## 3. Segmentation comparison

Open **Segmentation comparison**, upload one pedestrian image and select Otsu, Watershed, K-means and YOLO11n-seg. To calculate metrics, also upload a binary ground-truth mask of the same scene (white = foreground person, black = background).

- Dice and IoU: higher is better.
- Hausdorff distance: lower is better; it is measured in pixels.
- Do not call the results quantitative evaluation if no ground-truth mask is supplied.

## 4. Reproducible Penn-Fudan benchmark

The Penn-Fudan dataset is a small pedestrian instance-segmentation dataset with paired images and pixel-level pedestrian instance masks. The PyTorch tutorial documents the download URL and folder layout: https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html

Download, extract, convert instance masks into binary pedestrian masks and create the fixed split manifest:

```powershell
python scripts/download_pennfudan.py
```

Run the test-set benchmark with three K-means seeds:

```powershell
python scripts/benchmark_segmentation.py --split test --seeds 11,22,33
```

For a faster smoke test:

```powershell
python scripts/benchmark_segmentation.py --split test --max-images 3 --skip-deep
```

Outputs:

- `data/pennfudan/splits_seed42.csv` — fixed train/validation/test assignment.
- `outputs/segmentation_benchmark.csv` — per-image scores.
- `outputs/segmentation_benchmark_summary.csv` — mean scores grouped by preprocessing and method.

The script compares raw input, median denoising, CLAHE, unsharp masking and the complete three-step pipeline. Otsu and Watershed are deterministic; K-means is evaluated with seeds 11, 22 and 33; YOLO uses a fixed pretrained checkpoint. The fixed split is generated once from the sorted dataset files and should be committed to GitHub after preparation. Do not regenerate it between experiments.

## 5. Suggested research experiments

| Experiment | Controlled setting | What to record |
|---|---|---|
| Preprocessing ablation | Raw vs median vs CLAHE vs unsharp vs combined | Dice, IoU, Hausdorff; brightness/contrast/sharpness |
| Classical vs deep segmentation | Same images and masks | Otsu, Watershed, K-means, YOLO11n-seg metrics |
| Tracking comparison | Same video, model, resolution, confidence | ByteTrack vs BoT-SORT; FPS, visible track IDs, qualitative ID switches |
| Occlusion analysis | Short clips with low / partial / heavy occlusion | Track fragmentation, ID switches observed by manual review, recovery after reappearance |

For benchmark tracking metrics such as IDF1, MOTA and HOTA, use a labelled MOT dataset and TrackEval. The video app's count of IDs and FPS are diagnostics, not replacements for these metrics.

## 6. Project structure

```text
TRACKVISION/
├── app.py
├── requirements.txt
├── trackvision/
│   ├── processing.py
│   ├── segmentation.py
│   ├── metrics.py
│   ├── tracking.py
│   └── dataset.py
├── scripts/
│   ├── download_pennfudan.py
│   └── benchmark_segmentation.py
├── docs/
│   ├── course_alignment.md
│   ├── research_proposal.md
│   ├── dataset_card.md
│   └── defense_notes.md
├── data/       # downloaded locally; excluded from Git
└── outputs/    # run results; commit selected CSV/figures only
```

## Limitations to state honestly

- YOLO11n-seg is a pretrained general-purpose COCO model; this project does not fine-tune it on Penn-Fudan.
- Otsu / Watershed / K-means use generic foreground heuristics and may under-segment a person or include background in cluttered scenes.
- Penn-Fudan is small and should not be presented as a complete crowd-tracking benchmark.
- Track IDs are temporary identities within one video; no facial recognition or real-world identity is performed.
- Trajectory speed is in pixels per frame / pixels per second, not metres per second, unless the camera is calibrated.
- Results are not clinical, security or behavioural predictions.

## GitHub checklist

```powershell
git init
git add .
git commit -m "Initial TRACKVISION implementation"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/TRACKVISION.git
git push -u origin main
```

Commit the fixed split manifest, code, README, requirements and selected experiment outputs. Do **not** commit virtual environments, model weights, large raw datasets or private videos.

## 7. Local webcam (optional)

On a Windows laptop with a working webcam:

```powershell
python scripts/webcam_tracking.py --tracker bytetrack.yaml --median --clahe --sharpen
```

Press **Q** to stop. BoT-SORT can be selected with `--tracker botsort.yaml`.

## 8. Same-video tracker comparison

```powershell
python scripts/compare_trackers.py --video "C:\path\to\pedestrians.mp4" --max-frames 600
```

This runs ByteTrack and BoT-SORT with the same pretrained model, input video, confidence setting, resolution and preprocessing pipeline, then saves a diagnostic CSV and two annotated videos under `outputs/tracker_comparison/`. It reports speed and track-length diagnostics, not benchmark IDF1/MOTA/HOTA.

## References

- Pizer et al. (1987), *Adaptive histogram equalization and its variations*, DOI: https://doi.org/10.1016/S0734-189X(87)80186-X
- Otsu (1979), *A Threshold Selection Method from Gray-Level Histograms*, DOI: https://doi.org/10.1109/TSMC.1979.4310076
- Zhang et al. (2022), *ByteTrack*, ECCV: https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf
- Aharon et al. (2022), *BoT-SORT*: https://arxiv.org/abs/2206.14651
- Ultralytics, YOLO11 model documentation: https://docs.ultralytics.com/models/yolo11
- PyTorch TorchVision tutorial, Penn-Fudan dataset: https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html

**Licensing note:** review Ultralytics' current software/model licensing terms before public redistribution or commercial use.
