# TRACKVISION: Real-time multi-person detection, segmentation and tracking with computer vision

**Research paper — Computer Vision and Image Processing**  
**Dakar American University of Science and Technology (DAUST)**  
**December 2026**

---

## Abstract

Pedestrian segmentation performance depends not only on the segmentation algorithm but also on the visual characteristics of its input. This study examines how classical image-enhancement operations affect pedestrian foreground segmentation when paired with classical and deep-learning segmentation methods. Five input configurations are evaluated: unmodified images, median filtering, Contrast Limited Adaptive Histogram Equalization (CLAHE), unsharp masking, and a combined median–CLAHE–unsharp pipeline. Four segmentation approaches are compared: Otsu thresholding, marker-controlled watershed, LAB-space K-means clustering, and a pretrained YOLO11n-seg model using its person class. Experiments use the Penn-Fudan Pedestrian Database and a fixed test split of 27 images. The original instance masks are converted to binary pedestrian foreground masks, so the quantitative task is binary foreground segmentation rather than instance separation. K-means is repeated with three initialization seeds (11, 22, and 33). Results show that CLAHE produces the highest mean Dice and IoU among the tested preprocessing configurations for all three classical methods: Dice rises from 0.2609 to 0.3086 for Otsu, from 0.1918 to 0.2643 for watershed, and from 0.2767 to 0.3201 for K-means. The pretrained YOLO11n-seg model is substantially stronger in overlap, with median filtering producing the highest mean Dice (0.8897) and IoU (0.8075), while CLAHE produces its lowest mean approximate Hausdorff distance (56.44 pixels). The combined pipeline does not outperform the best individual operation. The paper also describes TRACKVISION, an application that integrates pedestrian detection, segmentation and multi-object tracking. Tracking is presented as an engineering demonstration, not a formal benchmark, because labelled identity ground truth and tracking metrics are not available. The findings indicate that preprocessing effects are method-dependent and should be assessed jointly with the downstream segmentation algorithm.

**Keywords:** pedestrian segmentation; image enhancement; CLAHE; median filtering; unsharp masking; Otsu thresholding; watershed; K-means; YOLO11n-seg; multi-object tracking.

## 1. Introduction

Pedestrian segmentation identifies the image pixels belonging to people. It is useful in applications such as scene understanding, video analytics and intelligent transportation, but its accuracy can be affected by noise, local contrast, illumination, background texture and object boundaries. A segmentation algorithm receives the image as input; therefore, changes made before segmentation may influence the resulting mask.

Classical image enhancement provides several practical operations for modifying image appearance. Median filtering suppresses local outliers while often retaining edges better than linear smoothing. CLAHE enhances local contrast while limiting excessive amplification. Unsharp masking increases local detail and edge sharpness [1], [2], [6]. These operations are frequently used as preprocessing, but a visually clearer image does not automatically imply a more accurate segmentation mask.

The response may also depend on the segmentation method. Otsu thresholding selects a global intensity threshold from the image histogram [3]. Watershed segmentation uses image topography and marker information to separate regions [4]. K-means groups pixels according to feature similarity [5]. These classical methods use low-level image properties and do not inherently encode the semantic concept of a pedestrian. A pretrained instance-segmentation model such as YOLO11n-seg uses learned visual features and may react differently to the same preprocessing operations [10].

This project therefore investigates the relationship between classical preprocessing and downstream pedestrian segmentation using a controlled image-level comparison. In addition to the experiment, TRACKVISION implements a video application that combines person detection, segmentation and multi-object tracking. The quantitative segmentation study and the tracking demonstration are kept distinct: the former has pixel-level reference masks, while the latter does not have labelled identity ground truth for formal multi-object tracking evaluation.

### 1.1 Research question

**How do classical image-enhancement techniques affect pedestrian segmentation and tracking under challenging conditions?**

The supporting questions are:

1. Which preprocessing technique produces the greatest improvement in classical pedestrian segmentation?
2. Do classical segmentation methods and pretrained deep-learning segmentation respond differently to the same preprocessing operations?
3. How sensitive is K-means segmentation to random initialization under different preprocessing configurations?
4. What types of segmentation errors remain after preprocessing?

### 1.2 Objectives

The objectives are to: (i) implement and visualise median filtering, CLAHE and unsharp masking; (ii) compare Otsu, marker-controlled watershed and LAB K-means; (iii) evaluate these methods alongside pretrained YOLO11n-seg; (iv) measure Dice, IoU and approximate symmetric Hausdorff distance; (v) conduct a controlled preprocessing ablation; (vi) examine K-means initialization sensitivity using three seeds; (vii) inspect representative errors; and (viii) provide an interactive pedestrian detection, segmentation and tracking application with reproducible project documentation.

### 1.3 Contributions

The work makes an applied and reproducibility contribution rather than proposing a new segmentation algorithm. Its contributions are:

- a fixed-split comparison of five preprocessing configurations across three classical segmentation methods and one pretrained deep model;
- quantitative reporting of overlap and boundary-distance metrics;
- a three-seed sensitivity analysis for K-means initialization;
- image-level error-analysis examples; and
- an integrated software prototype for person detection, segmentation and tracking.

## 2. Related work

### 2.1 Image enhancement

Median filtering is a nonlinear neighbourhood operation that replaces a pixel with the median of nearby values. It is commonly used to suppress impulse-like noise while limiting edge blurring relative to some linear filters [2]. CLAHE is a local histogram-equalization method that clips histogram peaks before redistribution, reducing the excessive contrast amplification that can occur with unconstrained adaptive histogram equalization [1], [6]. Unsharp masking enhances detail by adding a scaled high-frequency residual, typically obtained by subtracting a blurred image from the original [2]. The three operations target different image properties; their effects on segmentation therefore need not be additive.

### 2.2 Classical segmentation

Otsu's method automatically chooses a threshold by maximizing between-class variance in the grayscale histogram [3]. It is efficient and does not require training data, but its global threshold can be unsuitable when foreground and background intensities overlap or illumination varies spatially. The watershed transform interprets an image as a topographic surface and identifies catchment-basin boundaries; marker-controlled variants use foreground and background markers to constrain the segmentation [4]. K-means partitions feature vectors into clusters by minimizing within-cluster squared distances [5]. When applied to LAB colour features, it can group pixels by colour similarity, but cluster membership is not equivalent to semantic object identity.

### 2.3 Deep segmentation and tracking

YOLO11 includes instance-segmentation model variants. This study uses the pretrained YOLO11n-seg checkpoint and selects the person class; it is not fine-tuned on Penn-Fudan [10]. ByteTrack associates detections across frames by also using lower-confidence detections in its association process [7]. BoT-SORT combines motion and appearance cues for multi-object association [8]. TRACKVISION integrates these trackers as selectable video-tracking backends. Their inclusion in the application does not imply a benchmark comparison unless identity-labelled video and an appropriate evaluation protocol are available.

### 2.4 Research focus

The study focuses on a specific controlled question: whether the same individual or combined enhancement operations change binary pedestrian-mask quality differently for classical heuristic segmenters and a pretrained learned segmenter. It does not claim that no previous research has examined preprocessing or segmentation. The practical gap addressed here is the lack of a project-specific, same-test-image ablation across these selected methods, with explicit reporting of both overlap and boundary-distance behaviour.

## 3. Materials and methods

### 3.1 Dataset

The Penn-Fudan Pedestrian Database contains 170 pedestrian images with corresponding instance masks and 345 labelled pedestrian instances [9]. Each original mask encodes pedestrian instances. For this experiment, masks are converted programmatically to binary foreground masks: pixel value 0 denotes background and value 1 denotes any pedestrian foreground pixel. This merges all pedestrians into a single foreground class. Consequently, the reported Dice and IoU scores do not measure instance separation or per-person mask identity.

The image-level split is fixed and generated deterministically with seed 42:

| Partition | Images | Proportion (approx.) |
|---|---:|---:|
| Training | 118 | 69.4% |
| Validation | 25 | 14.7% |
| Test | 27 | 15.9% |
| **Total** | **170** | **100%** |

The manifest is `data/pennfudan/splits_seed42.csv`. All preprocessing and segmentation configurations are evaluated on the same 27 test images and corresponding binary masks. The train and validation partitions are retained in the project split for reproducibility; the reported ablation values are test-set results.

### 3.2 Preprocessing configurations

Five configurations are compared:

1. **Raw:** no additional preprocessing operation.
2. **Median:** median filtering with a 3 × 3 kernel.
3. **CLAHE:** local contrast enhancement applied to the L channel of LAB colour space.
4. **Unsharp:** sharpening using a Gaussian-blurred image to form a detail residual.
5. **Full pipeline:** median filtering → CLAHE → unsharp masking.

The individual operations are tested separately so their effects can be distinguished from the combined pipeline. The exact project implementation and defaults are maintained in the repository. The purpose is not to claim that these settings are universally optimal, but to compare them consistently within the same experiment.

### 3.3 Segmentation methods

Four segmentation approaches are evaluated:

- **Otsu:** global grayscale threshold selection, followed by the project's morphological cleaning steps.
- **Marker-controlled watershed:** marker-guided region separation using image-gradient/topographic information.
- **LAB K-means:** unsupervised clustering of pixel colour features in LAB space, converted to a binary foreground prediction using the project's foreground-selection rule.
- **YOLO11n-seg (person):** pretrained Ultralytics instance-segmentation checkpoint, with the COCO person class selected. The model is not fine-tuned on Penn-Fudan; the confidence threshold used in the benchmark is 0.25.

The three classical methods and the deep method are run against the same test images and binary reference masks for each preprocessing configuration. K-means is executed with random seeds 11, 22 and 33. Otsu and watershed are treated as deterministic under fixed inputs and settings; YOLO uses a fixed pretrained checkpoint.

### 3.4 Experimental design

The ablation varies one preprocessing condition at a time while keeping the test image, reference mask, segmentation method and downstream evaluation procedure unchanged. The configurations are raw, median, CLAHE, unsharp and full pipeline. The benchmark contains 27 images × 5 preprocessing configurations × 6 method/seed variants (Otsu, watershed, three K-means seeds, and YOLO), giving 810 per-image result rows. Summary tables report means over the 27 test images; K-means summaries aggregate the three initialisation seeds as described in the experiment output.

The analysis is descriptive. No paired statistical significance test, confidence interval or population-level inference is claimed. The three K-means seeds are used to inspect initialization sensitivity, not as three independent repetitions of the full dataset experiment.

### 3.5 Evaluation metrics

Let P denote the predicted binary foreground mask and G the binary ground-truth mask.

**Dice coefficient** measures overlap:

\[
\mathrm{Dice}(P,G)=\frac{2|P\cap G|}{|P|+|G|}.
\]

**Intersection over Union (IoU)** measures intersection relative to union:

\[
\mathrm{IoU}(P,G)=\frac{|P\cap G|}{|P\cup G|}.
\]

For both metrics, larger values indicate better foreground overlap. If both masks are empty, the implementation returns 1.0; if only one is empty, it returns 0.0.

**Approximate symmetric Hausdorff distance (pixels)** is calculated from distance transforms of the two binary masks. The implementation computes the maximum of the predicted foreground's distance to the ground-truth foreground and the ground-truth foreground's distance to the predicted foreground, using OpenCV's L2 distance transform with a 3-pixel mask. This is an approximate symmetric distance-transform estimate, not an exact continuous boundary Hausdorff calculation. Smaller values indicate closer spatial agreement. If both masks are empty, the value is 0; if only one is empty, it is infinite. When dimensions differ, the predicted mask is resized to the reference dimensions using nearest-neighbour interpolation before scoring.

Dice and IoU emphasize region overlap, whereas Hausdorff distance is sensitive to the largest spatial discrepancy. The metrics can therefore move in different directions, as observed in the results.

### 3.6 K-means seed-stability analysis

K-means is run with seeds 11, 22 and 33 under each preprocessing configuration. For Dice, IoU and Hausdorff, the reported stability measure is the observed range across these three seed-specific results. A smaller range indicates less observed variation across the selected initializations. These ranges are not confidence intervals, standard errors or significance estimates.

### 3.7 Error analysis

The five lowest raw-image YOLO11n-seg Dice cases are selected for visual inspection. Each panel includes the original image, binary ground-truth mask, predicted mask and an error overlay. Metric ranking is used to select difficult examples; a low score alone is not treated as proof of a particular cause. Claims about occlusion, clutter or boundary ambiguity are made only where visible in the actual image panels.

### 3.8 Tracking subsystem

The TRACKVISION application includes a video workflow that uses YOLO11n-seg for person detection/segmentation and offers ByteTrack and BoT-SORT for associating detections across frames. The interface can display temporary track IDs, bounding boxes, masks and image-plane trajectories, and export annotated video and tabular frame/detection information. The tracker comparison is intended as an engineering demonstration under a consistent video/model/input setup.

No labelled multi-object identity ground truth is available for the demonstrated video workflow. Therefore, the paper does not report IDF1, MOTA or HOTA, and it does not claim a quantitative causal effect of preprocessing on tracking quality. Any displayed trajectory speed is in image coordinates (pixels per frame or pixels per second); it is not a physical speed in metres per second without camera calibration. Although the project title uses “real-time”, no controlled FPS benchmark is reported here; real-time operation is an application goal, not a measured performance conclusion.

## 4. Results

### 4.1 Overall ablation results

Table 2 reports the mean Dice, IoU and approximate symmetric Hausdorff distance for each method and preprocessing configuration over the 27-image test set. Higher Dice/IoU and lower Hausdorff are preferable.

| Method | Preprocessing | Dice ↑ | IoU ↑ | Hausdorff (px) ↓ |
|---|---|---:|---:|---:|
| Otsu | Raw | 0.2609 | 0.1596 | 237.84 |
| Otsu | Median | 0.2493 | 0.1526 | 237.90 |
| Otsu | CLAHE | **0.3086** | **0.1903** | 243.60 |
| Otsu | Unsharp | 0.2611 | 0.1598 | 237.87 |
| Otsu | Full pipeline | 0.2902 | 0.1776 | 243.56 |
| Watershed | Raw | 0.1918 | 0.1199 | 241.74 |
| Watershed | Median | 0.1822 | 0.1123 | 235.61 |
| Watershed | CLAHE | **0.2643** | **0.1622** | **227.95** |
| Watershed | Unsharp | 0.1898 | 0.1181 | 241.70 |
| Watershed | Full pipeline | 0.2381 | 0.1455 | 236.68 |
| K-means | Raw | 0.2767 | 0.1749 | 224.92 |
| K-means | Median | 0.2746 | 0.1735 | 225.39 |
| K-means | CLAHE | **0.3201** | **0.2023** | 233.87 |
| K-means | Unsharp | 0.2802 | 0.1774 | 225.77 |
| K-means | Full pipeline | 0.3067 | 0.1918 | 233.40 |
| YOLO11n-seg (person) | Raw | 0.8877 | 0.8046 | 61.29 |
| YOLO11n-seg (person) | Median | **0.8897** | **0.8075** | 60.88 |
| YOLO11n-seg (person) | CLAHE | 0.8893 | 0.8070 | **56.44** |
| YOLO11n-seg (person) | Unsharp | 0.8876 | 0.8046 | 58.73 |
| YOLO11n-seg (person) | Full pipeline | 0.8828 | 0.7962 | 61.62 |

**Table 2.** Mean segmentation metrics on the fixed 27-image Penn-Fudan test split. K-means results summarize the three tested initialisation seeds. Bold indicates the best value within each method and metric.

### 4.2 Effect of CLAHE on classical segmentation

CLAHE produces the highest mean Dice and IoU among the five preprocessing configurations for all three classical methods. Relative to raw input:

- Otsu Dice increases from 0.2609 to 0.3086 (+18.3%); IoU increases from 0.1596 to 0.1903 (+19.2%).
- Watershed Dice increases from 0.1918 to 0.2643 (+37.8%); IoU increases from 0.1199 to 0.1622 (+35.3%).
- K-means Dice increases from 0.2767 to 0.3201 (+15.7%); IoU increases from 0.1749 to 0.2023 (+15.7%).

The Hausdorff metric qualifies this improvement. For Otsu, the mean distance increases from 237.84 px on raw images to 243.60 px with CLAHE. For K-means, it increases from 224.92 px to 233.87 px. Watershed improves on all three metrics with CLAHE: its Hausdorff value decreases from 241.74 px to 227.95 px. Thus, better average overlap does not necessarily imply a smaller worst-case spatial discrepancy.

![Otsu preprocessing ablation](paper/figures/ablation_otsu.png)

**Figure 1.** Otsu segmentation metrics across the five preprocessing configurations.

![Watershed preprocessing ablation](paper/figures/ablation_watershed.png)

**Figure 2.** Marker-controlled watershed metrics across the five preprocessing configurations.

![K-means preprocessing ablation](paper/figures/ablation_k_means.png)

**Figure 3.** LAB K-means metrics across the five preprocessing configurations.

### 4.3 Response of pretrained YOLO11n-seg

YOLO11n-seg achieves higher mean Dice and IoU than the three classical baselines under every tested preprocessing configuration. Its response to preprocessing is comparatively small. Median filtering produces the highest mean Dice (0.8897) and IoU (0.8075), compared with raw values of 0.8877 and 0.8046. CLAHE produces the lowest mean approximate Hausdorff distance (56.44 px), compared with 61.29 px for raw images. The full pipeline gives lower Dice (0.8828) and IoU (0.7962) than raw input.

These findings apply to the selected pretrained YOLO11n-seg checkpoint and the Penn-Fudan test split. The model is not fine-tuned on this dataset, and the results should not be generalized to all deep segmentation models.

![YOLO11n-seg preprocessing ablation](paper/figures/ablation_yolo11n_seg_person.png)

**Figure 4.** Pretrained YOLO11n-seg person-mask metrics across the five preprocessing configurations.

### 4.4 Individual operations and the combined pipeline

Median filtering slightly decreases Dice and IoU for Otsu, watershed and K-means relative to raw input. Its effect on YOLO11n-seg is small but positive for overlap, producing the best Dice and IoU means for that model. Unsharp masking causes only small changes in overlap metrics and does not outperform CLAHE for the classical methods. The combined median–CLAHE–unsharp pipeline improves classical overlap relative to raw input, but it does not surpass CLAHE alone. For YOLO11n-seg, the combined pipeline has the lowest Dice and IoU among the five configurations. The results therefore do not support the assumption that stacking several individually motivated operations necessarily yields the best segmentation.

### 4.5 K-means seed stability

Table 3 reports the observed range across seeds 11, 22 and 33. CLAHE has the smallest Dice range (0.00473) and IoU range (0.00335). The full pipeline has the largest Dice range (0.02170) and IoU range (0.01429). Median filtering has the smallest Hausdorff range (0.246 px). These differences indicate that the observed sensitivity to initialization varies by preprocessing condition, but three seeds are insufficient for claims about a broader distribution or statistical significance.

| Preprocessing | Dice range | IoU range | Hausdorff range (px) |
|---|---:|---:|---:|
| CLAHE | **0.00473** | **0.00335** | 1.613 |
| Full pipeline | 0.02170 | 0.01429 | 1.648 |
| Median | 0.01075 | 0.00634 | **0.246** |
| Raw | 0.01430 | 0.00986 | 1.256 |
| Unsharp | 0.01295 | 0.00736 | 1.537 |

**Table 3.** Observed between-seed ranges for K-means. Smaller ranges indicate less variation across the three tested initializations.

![K-means seed stability](paper/figures/kmeans_seed_stability.png)

**Figure 5.** K-means metric ranges across seeds 11, 22 and 33 for each preprocessing configuration.

### 4.6 Error analysis

The five lowest raw-image YOLO11n-seg Dice cases are listed in Table 4. FudanPed00029 also has a high approximate Hausdorff distance of 216.79 px; FudanPed00027 has 139.46 px. The contact sheet presents the original image, reference mask, predicted mask and error overlay for these examples. The panels demonstrate that the metric ranking corresponds to visible differences between the predicted and reference masks. The paper does not attribute every error to a single cause; such explanations require image-specific visual inspection.

| Image | Dice | IoU | Hausdorff (px) |
|---|---:|---:|---:|
| FudanPed00029 | 0.6724 | 0.5064 | 216.79 |
| FudanPed00008 | 0.7291 | 0.5737 | 51.98 |
| FudanPed00007 | 0.7849 | 0.6460 | 44.38 |
| FudanPed00002 | 0.7958 | 0.6608 | 39.15 |
| FudanPed00027 | 0.8522 | 0.7425 | 139.46 |

**Table 4.** Five lowest raw-image YOLO11n-seg Dice cases on the test split.

![YOLO raw-image error-analysis contact sheet](paper/figures/error_analysis_contact_sheet.png)

**Figure 6.** Error-analysis panels for the five lowest raw-image YOLO11n-seg Dice cases. The reported Dice, IoU and approximate Hausdorff values are printed in each panel.

### 4.7 Tracking subsystem results and scope

The application implements person detection/segmentation, selectable ByteTrack and BoT-SORT association, temporary IDs, bounding boxes, masks, trajectories and video/CSV outputs. However, the available evidence does not include labelled tracking identities or a controlled benchmark with ground-truth trajectories. No numerical tracker ranking or IDF1/MOTA/HOTA score is therefore reported. Similarly, no FPS measurement is presented as an experimental result. The tracking subsystem is a functional engineering component that complements, but is not quantitatively validated by, the Penn-Fudan segmentation experiment.

## 5. Discussion

The results answer the research question in a method-dependent way. CLAHE is the strongest individual preprocessing choice for mean Dice and IoU among the three classical methods. The likely practical interpretation is that local contrast enhancement changes the intensity and colour relationships used by these heuristic methods, making foreground/background separation more favourable on this particular test split. This explanation is consistent with the measured results, but the experiment does not isolate specific illumination categories or establish a causal mechanism beyond the controlled preprocessing comparison.

The response of YOLO11n-seg is different. Its overlap scores are already high on this dataset and change only slightly under median filtering and CLAHE. The full pipeline reduces its overlap scores relative to raw input. This supports the hypothesis that preprocessing effects depend on the downstream model, and it cautions against applying every available enhancement operation by default.

The Hausdorff results also show why more than one metric is needed. Otsu and K-means obtain better overlap with CLAHE but worse approximate Hausdorff distance than with raw images. This means that the overall foreground area can agree more closely while a small number of spatially distant pixels remain. A single overlap metric would conceal this trade-off.

The K-means seed analysis indicates that initialization variability is not identical across preprocessing configurations. CLAHE has the narrowest Dice and IoU ranges in the three tested runs, while the full pipeline has the widest. Because only three seeds were used, these observations should be treated as a small sensitivity check rather than a robust uncertainty estimate.

The tracking component broadens the software demonstration from static segmentation to video. Nevertheless, the tracking subsystem cannot inherit the quantitative validation of the image-mask experiment. Formal tracking evaluation requires video sequences with identity-labelled ground truth and a protocol for computing metrics such as IDF1, MOTA or HOTA. The current implementation should therefore be presented honestly as an application demonstration.

## 6. Limitations and threats to validity

1. **Dataset size and coverage:** Penn-Fudan contains 170 images and does not represent all pedestrian environments, camera viewpoints or challenging conditions.
2. **Binary mask conversion:** Original instance identities are collapsed into one foreground class. The experiment evaluates pedestrian foreground segmentation, not instance-level separation.
3. **Limited test sample:** The quantitative test set contains 27 images. Results may vary on a larger or more diverse dataset.
4. **Pretrained deep model:** YOLO11n-seg is not fine-tuned on Penn-Fudan. Results describe the selected pretrained checkpoint only.
5. **Classical method assumptions:** Otsu, watershed and K-means use intensity, gradients, morphology or colour features and do not inherently encode pedestrian semantics.
6. **Descriptive statistics:** No significance tests or confidence intervals are reported. The K-means experiment uses three initialization seeds only.
7. **Approximate Hausdorff implementation:** The distance-transform calculation is an approximate symmetric estimate in pixels, not a continuous boundary-based exact Hausdorff measure.
8. **Controlled-condition coverage:** The experiment varies preprocessing but does not separately label and test lighting, blur, occlusion or crowd-density strata.
9. **Tracking ground truth:** The video demonstration lacks labelled identity ground truth; no formal MOT metrics are reported.
10. **Real-time performance:** The title reflects the intended application capability. This paper does not provide a controlled throughput/FPS benchmark.
11. **Calibration:** Trajectories are in image coordinates and cannot be interpreted as physical distances or speeds without camera calibration.

## 7. Conclusion and future work

This study evaluated how median filtering, CLAHE, unsharp masking and their combined pipeline affect pedestrian foreground segmentation across Otsu, marker-controlled watershed, LAB K-means and pretrained YOLO11n-seg. On the fixed 27-image Penn-Fudan test split, CLAHE produced the highest mean Dice and IoU for all three classical methods. The relative Dice improvements over raw input were approximately 18.3% for Otsu, 37.8% for watershed and 15.7% for K-means. For YOLO11n-seg, median filtering produced the highest mean Dice and IoU, while CLAHE produced the lowest mean approximate Hausdorff distance. The combined pipeline did not outperform the best individual operation, demonstrating that preprocessing effects are model-dependent and not necessarily cumulative.

The K-means seed analysis showed the smallest observed Dice and IoU ranges with CLAHE, while the full pipeline produced the largest ranges. Error-analysis panels highlighted examples where the predicted masks differed from the binary reference masks. These results should be interpreted within the limits of the small dataset, binary mask evaluation and descriptive experimental design.

TRACKVISION additionally provides an integrated pedestrian detection, segmentation and tracking application with ByteTrack and BoT-SORT options. Because labelled tracking identity ground truth and a controlled FPS benchmark are not available, the tracking component is reported as an engineering demonstration rather than a quantitatively validated MOT system.

Future work should evaluate the pipeline on a larger and more diverse pedestrian dataset; preserve instance-level annotations for instance segmentation metrics; stratify images by measurable image conditions; repeat stochastic experiments with more seeds; add paired uncertainty analysis; and evaluate tracking on a labelled MOT dataset using IDF1, MOTA and HOTA. A controlled hardware and resolution protocol should also be used before making measured real-time performance claims.

## References

[1] S. M. Pizer et al., “Adaptive histogram equalization and its variations,” *Computer Vision, Graphics, and Image Processing*, vol. 39, no. 3, pp. 355–368, 1987, doi: 10.1016/S0734-189X(87)80186-X.

[2] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.

[3] N. Otsu, “A threshold selection method from gray-level histograms,” *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979, doi: 10.1109/TSMC.1979.4310076.

[4] L. Vincent and P. Soille, “Watersheds in digital spaces: An efficient algorithm based on immersion simulations,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 13, no. 6, pp. 583–598, 1991, doi: 10.1109/34.87344.

[5] J. MacQueen, “Some methods for classification and analysis of multivariate observations,” in *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, vol. 1, 1967, pp. 281–297.

[6] K. Zuiderveld, “Contrast limited adaptive histogram equalization,” in *Graphics Gems IV*, P. S. Heckbert, Ed. Academic Press, 1994, pp. 474–485.

[7] Y. Zhang et al., “ByteTrack: Multi-object tracking by associating every detection box,” in *Computer Vision – ECCV 2022*, Lecture Notes in Computer Science, vol. 13682, 2022, pp. 1–21, doi: 10.1007/978-3-031-20047-2_1.

[8] N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, “BoT-SORT: Robust associations multi-pedestrian tracking,” arXiv:2206.14651, 2022. [Online]. Available: https://arxiv.org/abs/2206.14651.

[9] L. Wang, J. Shi, G. Song, and I.-F. Shen, “Penn-Fudan Database for Pedestrian Detection and Segmentation,” 2007. [Online]. Available: https://www.cis.upenn.edu/~jshi/ped_html/.

[10] Ultralytics, “YOLO11 models and instance segmentation documentation.” [Online]. Available: https://docs.ultralytics.com/models/yolo11. Accessed December 2026.

## Appendix A. Reproducibility information

**Project repository:** https://github.com/SMML-dev/TRACKVISION  
**Python:** 3.11.9  
**Recorded environment versions:** OpenCV 5.1.0; NumPy 2.4.6; Pandas 3.1.2; Streamlit 1.68.0; Ultralytics 8.4.236.  
**Dataset split manifest:** `data/pennfudan/splits_seed42.csv`  
**Benchmark command (Windows PowerShell):**

```powershell
python scripts/download_pennfudan.py
python scripts/benchmark_segmentation.py --split test --seeds 11,22,33
```

**Principal outputs:** `outputs/segmentation_benchmark.csv`, `outputs/segmentation_benchmark_summary.csv`, `outputs/ablation_study/ablation_summary.csv`, `outputs/ablation_study/ablation_per_image.csv`, K-means seed-stability reports, and error-analysis figures/CSVs. Raw dataset files and model weights are downloaded locally and are not intended to be committed to the repository.

## Appendix B. Dataset card summary

| Field | Description |
|---|---|
| Dataset | Penn-Fudan Pedestrian Database |
| Data type | RGB pedestrian images and pixel-level instance masks |
| Original size | 170 images; 345 pedestrian instances |
| Task in this paper | Binary pedestrian foreground segmentation |
| Mask transformation | All non-zero instance-mask pixels become foreground value 1; background remains 0 |
| Split | 118 train / 25 validation / 27 test; deterministic seed 42 |
| Test manifest | `data/pennfudan/splits_seed42.csv` |
| Intended use | Course research and reproducible segmentation comparison |
| Known limitation | Binary conversion discards per-instance identity; dataset is small and does not represent all real-world conditions |
| Data source | Penn-Fudan project page [9] |

## Appendix C. Interpretation guide

- Dice and IoU are overlap metrics; larger is better.
- Approximate symmetric Hausdorff distance is measured in pixels; smaller is better.
- The results are means over 27 test images and are descriptive, not significance-tested.
- The three random seeds apply to K-means initialization only.
- The binary masks represent all pedestrians as one foreground class.
- Tracking is an engineering demonstration without formal MOT ground-truth evaluation.
- “Real-time” in the title is not supported by a reported controlled FPS measurement in this paper.
