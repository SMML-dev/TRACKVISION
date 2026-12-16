# Alignment with the DAUST Image Processing and Computer Vision Lectures

| Course material | Concept used in TRACKVISION | Implementation |
|---|---|---|
| Module 2 — Classical Image Enhancement | Spatial-neighbourhood filtering | Median denoising in `trackvision/processing.py` |
| Module 2 — Classical Image Enhancement | Local contrast enhancement / point operations | CLAHE on the LAB lightness channel |
| Module 2 — Classical Image Enhancement | Sharpening | Unsharp masking |
| Module 3 — Frequency-Domain Processing | FFT → frequency mask → inverse FFT | Optional Gaussian low-pass demonstration |
| Module 4 — Image Restoration | Denoising as a practical preprocessing operation | Median denoising; no restoration-quality claim without a clean reference image |
| Module 4B — Morphological Image Processing | Opening and closing to remove specks and fill small holes | Morphological cleanup after classical segmentation |
| Module 5 — Image Segmentation | Thresholding, watershed and clustering | Otsu, marker-controlled watershed and LAB K-means baselines |
| Module 5 — Image Segmentation | Deep-learning segmentation | Pretrained YOLO11n-seg pedestrian segmentation |
| Module 5 — Image Segmentation | Segmentation quality evaluation | Dice, IoU and approximate symmetric Hausdorff distance against reference masks |
| Module 6 — Feature Extraction and Image Matching | Detection / description / matching concepts | Related background; the MVP uses ByteTrack / BoT-SORT association rather than claiming ORB feature matching is a person Re-ID model |
| Computer Vision Application | Multi-person detection and tracking | YOLO-based pedestrian detection and segmentation integrated with ByteTrack and BoT-SORT |

The design deliberately does not force every lecture topic into the product. The core research path is image enhancement → pedestrian segmentation → tracking, which follows the teacher's instruction to demonstrate image processing before detection and segmentation.