# TRACKVISION — results and discussion

## Experimental basis

The quantitative segmentation experiment uses the fixed Penn-Fudan test split of 27 images. Five preprocessing configurations are compared: raw input, median filtering, CLAHE, unsharp masking, and the combined pipeline (median → CLAHE → unsharp masking). The evaluated methods are Otsu, marker-controlled Watershed, LAB K-means, and pretrained YOLO11n-seg (person). K-means uses seeds 11, 22, and 33. The reported results are descriptive means; no statistical significance test is claimed.

## Main finding: CLAHE benefits the classical baselines

CLAHE produces the highest Dice and IoU means among the five preprocessing variants for all three classical methods.

- Otsu increases from Dice 0.2609 / IoU 0.1596 on raw images to 0.3086 / 0.1903 with CLAHE.
- Watershed increases from 0.1918 / 0.1199 to 0.2643 / 0.1622.
- K-means increases from 0.2767 / 0.1749 to 0.3201 / 0.2023.

These correspond to relative Dice improvements of approximately 18.3%, 37.8%, and 15.7%, respectively, compared with raw input. This supports the interpretation that local contrast enhancement can improve the foreground/background separability used by these classical methods on this dataset. It does not establish that CLAHE will help every image or every dataset.

The Hausdorff results qualify this conclusion. For Otsu, CLAHE increases the mean Hausdorff distance from 237.84 px to 243.60 px, despite improving overlap. K-means also has a higher Hausdorff distance with CLAHE (233.87 px) than on raw images (224.92 px). Watershed improves on all three reported metrics with CLAHE, with Hausdorff decreasing from 241.74 px to 227.95 px. Therefore, overlap and boundary-distance metrics do not always move together.

## Deep segmentation responds differently

YOLO11n-seg is already substantially stronger than the classical baselines in Dice and IoU. Its preprocessing response is small:

- Median filtering gives the highest YOLO Dice (0.8897) and IoU (0.8075).
- CLAHE gives the lowest mean Hausdorff distance (56.44 px), compared with 61.29 px on raw images.
- The combined pipeline produces lower Dice (0.8828) and IoU (0.7962) than raw input (0.8877 and 0.8046).

This is consistent with the model-dependent preprocessing hypothesis: the same transformation can have a substantial effect on heuristic classical segmentation and only a marginal or negative effect on a pretrained deep model. Since YOLO11n-seg was not fine-tuned on Penn-Fudan, the results describe this pretrained checkpoint under the tested conditions, not a general property of all deep segmentation systems.

## Individual operations and the combined pipeline

Median filtering slightly reduces the overlap scores of all three classical methods in this experiment. It does not produce a measurable overlap improvement for those methods. For YOLO, median filtering produces the best Dice and IoU means, though the differences from raw input are small.

Unsharp masking produces only small changes in Dice and IoU for every method. It does not outperform CLAHE for the classical baselines. The full pipeline improves classical overlap scores compared with raw input, but it does not surpass CLAHE alone. For YOLO, the full pipeline is the weakest of the five configurations on Dice and IoU. These results show that stacking individually motivated operations does not guarantee cumulative benefit.

## K-means seed stability

Across seeds 11, 22, and 33, CLAHE has the smallest observed between-seed ranges for Dice (0.00473) and IoU (0.00335). The full pipeline has the largest ranges for both metrics (0.02170 and 0.01429). Median filtering has the smallest Hausdorff range (0.246 px). These are observed ranges across three initialisation seeds, not confidence intervals, standard errors, or evidence of statistical significance. The seed experiment concerns K-means initialisation sensitivity only; it is not three independent repetitions of the entire benchmark.

## Error analysis

The five lowest raw-image YOLO Dice cases include FudanPed00029 (0.6724), FudanPed00008 (0.7291), FudanPed00007 (0.7849), FudanPed00002 (0.7958), and FudanPed00027 (0.8522). FudanPed00029 also has a large Hausdorff distance (216.79 px), and FudanPed00027 has 139.46 px. These values identify images for visual inspection; metric values alone do not establish the visual cause of each failure. The corresponding error-analysis panels should be reviewed before attributing failures to occlusion, background clutter, scale, or boundary ambiguity.

## Implications for the research question

Within the tested Penn-Fudan split, classical image enhancement affects pedestrian segmentation in a method-dependent way. CLAHE is the strongest individual preprocessing choice for the three classical methods on mean Dice and IoU, while median filtering is marginally best for YOLO overlap and CLAHE is best for YOLO Hausdorff distance. The combined pipeline is not uniformly best. This directly supports a nuanced answer: preprocessing matters, but its effect depends on the segmentation method and the evaluation metric.

The project also implements multi-person detection and tracking as a software demonstration. The segmentation experiment does not quantify tracking performance under controlled illumination or occlusion. Because the available video does not have labelled identity ground truth, do not claim IDF1, MOTA, HOTA, or a quantitative causal effect of preprocessing on tracking. Keep tracking as a separate qualitative engineering demonstration unless a labelled MOT evaluation is added.

## Limitations

1. The test set contains 27 images from a small dataset.
2. The original instance masks are collapsed into a binary pedestrian foreground mask; instance separation is not evaluated by these Dice/IoU scores.
3. YOLO11n-seg is pretrained and is not fine-tuned on Penn-Fudan.
4. The three seeds measure K-means initialisation sensitivity only.
5. The comparisons are descriptive; no statistical significance tests are reported.
6. The Hausdorff implementation uses distance transforms and should be described as an approximate symmetric Hausdorff distance in pixels.
7. The experiment does not isolate real-world lighting conditions or measure tracking metrics under occlusion.

## Suggested conclusion

The experiment demonstrates that classical preprocessing can improve pedestrian foreground segmentation, but the benefit is strongly dependent on the segmentation method. CLAHE yields the best mean Dice and IoU for Otsu, Watershed, and K-means, whereas median filtering gives the highest YOLO11n-seg overlap scores. The combined preprocessing pipeline does not outperform the best individual operation. These findings support evaluating preprocessing jointly with the downstream segmentation method rather than assuming that more preprocessing always produces better results.
