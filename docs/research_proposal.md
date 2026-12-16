# TRACKVISION — Mini research proposal

## Title
**TRACKVISION: Evaluating Image-Processing Preprocessing for Pedestrian Segmentation and Multi-Object Tracking Under Occlusion**

## Problem statement
Pedestrian tracking systems operate on image frames whose quality varies with illumination, sensor noise, contrast and partial occlusion. A detector/tracker may therefore receive images with weak local contrast, noise or unclear boundaries. This project studies whether explicit classical image-processing operations, applied before deep pedestrian segmentation and tracking, improve segmentation quality and practical tracking behaviour.

## Research question
How do median denoising, CLAHE and unsharp masking—individually and in combination—affect pedestrian segmentation quality and multi-object tracking performance under changing illumination and partial occlusion?

## Objectives
1. Implement and visualise at least three image-processing techniques before detection/segmentation.
2. Compare two classical segmentation baselines (Otsu and marker-controlled watershed) with a pretrained deep segmentation model (YOLO11n-seg); include K-means as an additional classical baseline.
3. Evaluate segmentation with Dice, IoU and symmetric Hausdorff distance on reference masks.
4. Demonstrate multi-person tracking using ByteTrack and BoT-SORT on identical video inputs.
5. Analyse failure cases such as low contrast, clutter, overlapping pedestrians and reappearance after occlusion.
6. Publish code, split manifest, run instructions and a dataset card.

## Methodology

### Stage A — Image processing
- Median filter (3×3): spatial-neighbourhood denoising.
- CLAHE: local contrast enhancement in the LAB lightness channel.
- Unsharp masking: edge/detail enhancement using a Gaussian-blurred residual.
- Optional frequency-domain Gaussian low-pass: FFT → Gaussian frequency mask → inverse FFT.

The main ablation compares raw images, each operation separately, and the combined median → CLAHE → unsharp pipeline. Report before/after examples and image statistics. Interpret sharpness/contrast statistics cautiously; higher values do not automatically imply better quality.

### Stage B — Segmentation
- Otsu global thresholding with morphological cleaning.
- Marker-controlled watershed initialised from an Otsu foreground estimate.
- K-means colour clustering in LAB (additional classical baseline).
- YOLO11n-seg pretrained instance masks filtered to the COCO person class.

Compare methods on the same images and binary pedestrian masks. Report Dice, IoU and symmetric Hausdorff distance. Classical segmentation outputs are heuristic and their errors must be shown rather than concealed.

### Stage C — Tracking demonstration
Use the YOLO11n-seg model with ByteTrack and BoT-SORT. Keep the detector checkpoint, input video, frame size and confidence threshold fixed when switching trackers. Report processing FPS, number of detections and track IDs observed; inspect ID switches and track fragmentation manually. Do not claim HOTA/IDF1/MOTA without labelled tracking ground truth and a valid evaluator.

## Dataset plan
Penn-Fudan Pedestrian is used for the segmentation benchmark because it provides pedestrian images and pixel-level instance masks. Its fixed image-level split is 70% train, 15% validation and 15% test, generated with seed 42 and written to `splits_seed42.csv`. The pretrained YOLO model is evaluated as-is; this version does not train or fine-tune a deep model. User-provided video clips are used for the tracking demonstration and should be described separately from the segmentation benchmark.

## Reproducibility
- Publish exact split manifest.
- Run stochastic K-means with seeds 11, 22 and 33.
- Record model checkpoint, library versions, preprocessing settings and confidence threshold.
- Commit code and README to GitHub.
- Keep raw data and private video files out of Git.

## Expected contribution
A controlled, reproducible comparison of how common classical image-processing operations affect pedestrian segmentation and a practical demonstration of how preprocessed person masks feed into multi-object tracking. The contribution is an experimental comparison and analysis, not a claim of a new tracking algorithm.

## Limitations
The Penn-Fudan benchmark is small and does not represent all crowded scenes. Classical masks rely on automatic foreground heuristics. The deep model is pretrained and not adapted to the dataset. The tracking demonstration does not yield benchmark-grade identity metrics without labelled sequences. Camera-plane movement is not calibrated to real-world speed.

## Selected references

1. Pizer, S. M., et al. (1987). *Adaptive histogram equalization and its variations*. Computer Vision, Graphics, and Image Processing, 39(3), 355–368. https://doi.org/10.1016/S0734-189X(87)80186-X
2. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms*. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
3. Zhang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf
4. Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*. arXiv:2206.14651. https://arxiv.org/abs/2206.14651
5. Ultralytics. *YOLO11 models and instance segmentation documentation*. https://docs.ultralytics.com/models/yolo11
6. PyTorch. *TorchVision Object Detection Finetuning Tutorial* (Penn-Fudan download and dataset structure). https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html
