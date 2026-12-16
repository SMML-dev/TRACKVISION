# Defense notes — TRACKVISION

## 30-second explanation
TRACKVISION is a pedestrian segmentation and multi-object tracking system. Before detection, it applies image-processing operations such as median denoising, CLAHE and unsharp masking. It then uses a pretrained YOLO segmentation model to detect people and generate pixel masks, while ByteTrack or BoT-SORT maintains temporary IDs across video frames. A separate segmentation experiment compares classical methods with the deep model using Dice, IoU and Hausdorff distance.

## Core concepts
- **Median filter:** replaces each pixel with the median of its neighbourhood; useful for impulse noise and often preserves edges better than a mean filter.
- **CLAHE:** applies histogram equalisation locally with clipping to limit over-amplification.
- **Unsharp masking:** adds a scaled detail residual to the original image to emphasise edges.
- **Otsu:** selects a global threshold by maximising between-class variance.
- **Watershed:** treats image regions like a landscape and expands labelled regions from markers until boundaries meet.
- **YOLO segmentation:** predicts object boxes/classes and pixel masks in one model.
- **Multi-object tracking:** associates detections across frames; each track ID is temporary and can change after long occlusion.
- **ByteTrack / BoT-SORT:** tracking-by-detection association methods; they are compared using identical detector outputs/settings.
- **Dice / IoU:** overlap measures comparing a predicted binary mask with reference ground truth.
- **Hausdorff distance:** worst-case boundary separation; lower is better.

## Questions the examiner may ask
**Why apply image processing first?** The assignment explicitly requires a visible image-processing stage before detection or segmentation. It also lets the experiment test whether contrast enhancement and denoising affect later masks.

**Why use CLAHE instead of only global histogram equalisation?** CLAHE works on local tiles and clips histogram amplification, which can be more controlled under locally varying illumination.

**Why compare classical and deep segmentation?** Classical methods are explainable and lightweight but depend on intensity/colour assumptions. Deep segmentation learns richer object representations but needs model weights and compute.

**Why report Dice and IoU?** They quantify overlap between a predicted mask and reference mask. Hausdorff adds a boundary-distance perspective.

**Does higher FPS prove better tracking?** No. Speed is only one dimension. Identity consistency requires labelled tracking metrics such as IDF1 or HOTA, or at least careful qualitative failure analysis.

**What is the main limitation?** The classical foreground methods use heuristics, Penn-Fudan is small, and the pretrained segmentation model is not fine-tuned on this project dataset.
