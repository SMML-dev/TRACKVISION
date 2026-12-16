# TRACKVISION — Mini Research Proposal

## Title

**Real-time multi-person detection, segmentation and tracking with computer vision**

## 1. Introduction and Problem Statement

Pedestrian segmentation is an important computer vision task in which the objective is to identify the pixels belonging to pedestrians in an image. Its performance can be affected by image characteristics such as noise, weak contrast, illumination variation and unclear object boundaries.

Classical image-processing techniques offer relatively simple ways to modify image quality before segmentation. Median filtering can reduce impulse noise, Contrast Limited Adaptive Histogram Equalization (CLAHE) can improve local contrast, and unsharp masking can enhance image details and edges. However, improving an image visually does not necessarily improve the accuracy of a segmentation algorithm.

The effect of preprocessing may also depend on the segmentation method. Classical methods such as Otsu thresholding, watershed segmentation and K-means clustering rely on image intensity, gradients or colour features. In contrast, a pretrained deep-learning model such as YOLO11n-seg uses learned visual representations to predict object masks.

This project investigates whether classical preprocessing improves pedestrian segmentation quality and whether its effect differs between classical segmentation methods and a pretrained deep-learning model.

TRACKVISION also implements a real-time pedestrian detection, segmentation and multi-object tracking application. Tracking is treated as a separate engineering demonstration because the available tracking videos do not provide labelled identity ground truth for a formal tracking benchmark.

## 2. Research Question

**Main research question:**

How do classical image-enhancement techniques affect pedestrian segmentation and tracking under challenging conditions?

### Supporting questions

1. Which preprocessing technique produces the greatest improvement in classical pedestrian segmentation?
2. Do classical segmentation methods and pretrained deep-learning segmentation respond differently to the same preprocessing operations?
3. How sensitive is K-means segmentation to random initialization under different preprocessing configurations?
4. What types of segmentation errors remain after preprocessing?

## 3. Research Objectives

1. Implement and visualise at least three classical image-processing techniques before segmentation.
2. Compare Otsu thresholding and marker-controlled watershed with an additional LAB K-means baseline.
3. Evaluate these classical methods against a pretrained YOLO11n-seg model.
4. Measure segmentation performance using Dice coefficient, Intersection over Union (IoU) and Hausdorff distance.
5. Perform a controlled preprocessing ablation study using identical test images and evaluation settings.
6. Investigate K-means sensitivity using three random seeds.
7. Visualise and explain representative segmentation failure cases.
8. Develop an interactive pedestrian detection, segmentation and tracking application.
9. Publish the implementation, fixed dataset split, experimental instructions and dataset documentation.

## 4. Literature Review

### 4.1 Image Enhancement and Preprocessing

Image enhancement is commonly used to improve image characteristics before subsequent analysis.

Pizer et al. (1987) investigated adaptive histogram equalization and its variations. Their work provides the foundation for local contrast enhancement methods. CLAHE extends this approach by limiting local histogram amplification to reduce excessive enhancement.

Median filtering is a nonlinear spatial filtering technique that replaces each pixel with the median value of its neighbourhood. It is particularly useful for impulse noise and can preserve edges better than some linear smoothing operations (Gonzalez and Woods, 2018).

Unsharp masking is a classical sharpening technique that enhances image details by adding a scaled high-frequency residual to the original image. Levi (1974) examined unsharp masking and related image enhancement techniques, while Polesel et al. (2000) investigated adaptive unsharp masking.

These techniques provide different preprocessing strategies. However, their visual improvements should not automatically be interpreted as improvements in segmentation accuracy. Their effects must be measured using reference annotations.

### 4.2 Classical Image Segmentation

Otsu (1979) introduced an automatic threshold-selection method that determines a threshold by analysing the image intensity histogram. It provides a simple baseline for separating foreground and background regions.

Watershed segmentation treats an image as a topographic surface and identifies boundaries between catchment basins. Vincent and Soille (1991) presented an efficient watershed algorithm based on immersion simulations. Marker-controlled watershed uses predefined foreground and background markers to guide segmentation.

K-means is an unsupervised clustering algorithm that groups observations according to feature similarity. In image segmentation, pixel colour information can be used to create clusters corresponding to different image regions.

These classical methods are computationally accessible and interpretable, but they do not inherently understand the semantic concept of a pedestrian. Their results can therefore be affected by background clutter, illumination and similarities between foreground and background colours.

### 4.3 Deep-Learning-Based Segmentation

Deep-learning segmentation models use features learned from training data to recognise objects and predict their spatial boundaries.

Ultralytics YOLO11 supports instance segmentation through dedicated segmentation checkpoints. This project uses the pretrained YOLO11n-seg model to obtain pedestrian masks without fine-tuning it on Penn-Fudan.

This provides a useful comparison between generic classical segmentation techniques and a learned semantic segmentation approach. However, the pretrained model's performance on the project dataset must be measured rather than assumed.

### 4.4 Multi-Object Tracking

Multi-object tracking aims to maintain consistent temporary identities for detected objects across video frames.

Zhang et al. (2022) introduced ByteTrack, which improves object association by considering both high-confidence and lower-confidence detections. Aharon et al. (2022) introduced BoT-SORT, which combines motion and appearance information for robust object association.

TRACKVISION implements both trackers using the same person segmentation model. Their comparison is intended to demonstrate tracking functionality and inspect practical behaviour, rather than establish a benchmark-level performance ranking.

## 5. Research Gap and Motivation

Existing image-processing methods provide established techniques for denoising, contrast enhancement and sharpening. Classical segmentation algorithms and deep-learning models also offer different approaches to extracting object regions.

However, the effect of applying these preprocessing operations is not necessarily consistent across segmentation methods. An operation that improves a classical thresholding result may provide little benefit to a pretrained deep-learning model.

This project addresses a focused experimental question: how do individual and combined classical preprocessing operations affect pedestrian segmentation quality across several segmentation approaches when evaluated on the same images, reference masks and experimental split?

The study also examines the sensitivity of K-means to random initialization and uses visual error analysis to identify cases where numerical improvements do not fully explain segmentation quality.

The contribution is a controlled comparison and reproducible engineering implementation. It does not claim to introduce a new segmentation or tracking algorithm.

## 6. Research Hypotheses

**H1 — Classical segmentation:** CLAHE will improve the average Dice and IoU scores of at least some classical segmentation methods by enhancing local contrast.

**H2 — Model-dependent preprocessing:** The effect of preprocessing will differ between classical segmentation methods and the pretrained YOLO11n-seg model.

**H3 — Combined preprocessing:** Combining median filtering, CLAHE and unsharp masking will not necessarily outperform every individual operation, because the effects of successive transformations may interact.

**H4 — K-means stability:** K-means segmentation results will vary across random initialisation seeds, and the degree of variation may depend on the preprocessing configuration.

These hypotheses are evaluated descriptively on the fixed test set. The study does not claim statistical significance from three K-means seeds.

## 7. Methodology

### 7.1 Dataset

The Penn-Fudan Pedestrian Database is used for the quantitative segmentation benchmark.

The dataset contains 170 pedestrian images and corresponding instance masks, with 345 labelled pedestrian instances.

The original instance masks are converted into binary foreground masks:

- 0 represents background.
- 1 represents pedestrian foreground.

This conversion combines all pedestrian instances into one foreground category. Consequently, the quantitative evaluation measures binary pedestrian foreground segmentation rather than individual instance separation.

The dataset is divided into:

| Split | Images |
|---|---:|
| Training | 118 |
| Validation | 25 |
| Testing | 27 |
| Total | 170 |

The image-level split is generated deterministically using seed 42 and stored in `data/pennfudan/splits_seed42.csv`.

The same test images and reference masks are used for every benchmark configuration.

### 7.2 Image Processing Techniques

Four preprocessing configurations are investigated individually and in combination.

**A. Median filtering**

- Kernel size: 3 × 3.
- Purpose: reduce local impulse noise.
- Expected effect: suppress noise while preserving important image boundaries.

**B. CLAHE**

- Applied to the LAB colour-space lightness channel.
- Purpose: improve local contrast.
- Expected effect: make regions with weak local contrast more distinguishable.

**C. Unsharp masking**

- Uses a Gaussian-blurred image to calculate a detail residual.
- Purpose: enhance edges and fine image details.
- Expected effect: improve the visibility of object boundaries.

**D. Combined pipeline**

The complete pipeline applies:

Median filtering → CLAHE → Unsharp masking.

The experimental configurations are:

1. Raw images.
2. Median filtering.
3. CLAHE.
4. Unsharp masking.
5. Combined preprocessing.

### 7.3 Segmentation Methods

Four segmentation approaches are evaluated.

**Classical methods:**

1. Otsu global thresholding with morphological cleaning.
2. Marker-controlled watershed.
3. LAB K-means clustering.

**Deep-learning method:**

4. Pretrained YOLO11n-seg, using the COCO person class.

The YOLO model is evaluated without fine-tuning on Penn-Fudan.

Each method is evaluated using the same test images and binary reference masks.

### 7.4 Evaluation Metrics

Three segmentation metrics are used.

**Dice coefficient**

Measures the overlap between predicted and reference foreground masks.

\[
Dice = \frac{2|P \cap G|}{|P|+|G|}
\]

**Intersection over Union**

Measures the intersection relative to the union of the two masks.

\[
IoU = \frac{|P \cap G|}{|P \cup G|}
\]

**Hausdorff distance**

Measures the maximum nearest-neighbour discrepancy between the predicted and reference foreground pixel sets. The implementation's exact distance definition is reported with the results.

For Dice and IoU, higher values indicate better overlap. For Hausdorff distance, lower values indicate closer agreement.

### 7.5 Preprocessing Ablation

A controlled ablation study compares the five preprocessing configurations for each segmentation method.

The segmentation method, test images, reference masks and downstream parameters are kept consistent between configurations.

The analysis records:

- Mean Dice coefficient.
- Mean IoU.
- Mean Hausdorff distance.
- Before-and-after image examples.
- Representative segmentation errors.

The purpose is to isolate the effect of each preprocessing operation.

### 7.6 K-means Seed Stability

K-means is evaluated using three random seeds:

- 11
- 22
- 33

The same test images are processed under each preprocessing configuration.

The variation in Dice, IoU and Hausdorff distance is examined to understand how random initialisation affects clustering-based segmentation.

These three seeds assess K-means initialisation sensitivity; they are not three independent dataset replications.

### 7.7 Error Analysis

Representative segmentation failures are inspected visually.

The analysis considers:

- Missed pedestrian regions.
- Incorrect background inclusion.
- Incomplete pedestrian boundaries.
- Difficult image backgrounds.
- Cases where the predicted mask differs substantially from the reference mask.

The purpose is to explain the limitations of the methods rather than relying exclusively on average numerical scores.

### 7.8 Multi-Object Tracking Demonstration

TRACKVISION also provides a real-time video-processing application.

The tracking subsystem uses:

- YOLO11n-seg for person detection and segmentation.
- ByteTrack and BoT-SORT for object association.
- Temporary track IDs.
- Bounding boxes, segmentation masks and image-plane trajectories.

When comparing the trackers, the same input video, detector checkpoint, frame size and confidence settings are maintained.

Processing FPS, detection counts, track IDs and qualitative continuity are inspected.

Because the demonstration does not use labelled tracking identity ground truth, it does not claim benchmark IDF1, MOTA or HOTA results.

## 8. Reproducibility

The project follows these reproducibility measures:

1. Public GitHub repository containing the implementation and documentation.
2. Fixed 70/15/15 Penn-Fudan split generated using seed 42.
3. Published split manifest.
4. Three K-means random seeds: 11, 22 and 33.
5. Recorded preprocessing configurations and model settings.
6. Documented Python and library versions.
7. Dataset card describing the dataset and binary mask conversion.
8. Documented commands for preparing the dataset and running the benchmark.

Raw datasets, large model weights and private video files are not committed to the repository.

## 9. Expected Contribution

The expected contribution is a reproducible experimental comparison of classical image preprocessing techniques applied to pedestrian segmentation.

The project provides:

- A comparison of classical and pretrained deep-learning segmentation.
- Quantitative measurements of preprocessing effects.
- An investigation of K-means initialisation sensitivity.
- Visual analysis of segmentation errors.
- A functional pedestrian detection, segmentation and tracking application.

The work combines an experimental study with a practical computer vision software prototype.

## 10. Limitations

The study has several limitations.

1. Penn-Fudan contains only 170 images and does not represent every pedestrian environment.
2. The binary mask conversion removes individual pedestrian instance identities.
3. Classical segmentation methods rely on image features and do not inherently recognise pedestrian semantics.
4. YOLO11n-seg is pretrained and is not fine-tuned on the project dataset.
5. The quantitative segmentation results do not establish performance under separately controlled illumination or occlusion categories.
6. The tracking demonstration lacks labelled identity ground truth for formal tracking evaluation.
7. Image-plane trajectories are not calibrated to real-world distances or speeds.
8. The results are specific to the selected dataset, model, preprocessing configurations and experimental settings.

## 11. References

1. Pizer, S. M., et al. (1987). Adaptive histogram equalization and its variations. *Computer Vision, Graphics, and Image Processing*, 39(3), 355–368. https://doi.org/10.1016/S0734-189X(87)80186-X

2. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.

3. Levi, L. (1974). Unsharp masking and related image enhancement techniques. *Computer Graphics and Image Processing*, 3(2), 163–177. https://doi.org/10.1016/S0146-664X(74)80005-5

4. Polesel, A., Ramponi, G., & Mathews, V. J. (2000). Image enhancement via adaptive unsharp masking. *IEEE Transactions on Image Processing*, 9(3), 505–510. https://doi.org/10.1109/83.826787

5. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076

6. Vincent, L., & Soille, P. (1991). Watersheds in digital spaces: An efficient algorithm based on immersion simulations. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 13(6), 583–598. https://doi.org/10.1109/34.87344

7. Zhang, Y., et al. (2022). ByteTrack: Multi-object tracking by associating every detection box. *European Conference on Computer Vision (ECCV)*. https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf

8. Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. https://arxiv.org/abs/2206.14651

9. Ultralytics. YOLO11 models and instance segmentation documentation. https://docs.ultralytics.com/models/yolo11

10. PyTorch. TorchVision object detection finetuning tutorial: Penn-Fudan dataset. https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html

11. Penn-Fudan Pedestrian Database. Pedestrian detection and segmentation dataset. https://www.cis.upenn.edu/~jshi/ped_html/