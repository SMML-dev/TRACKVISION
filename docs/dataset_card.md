# Dataset Card — Penn-Fudan Pedestrian Segmentation

## 1. Dataset identification

- **Dataset name:** Penn-Fudan Pedestrian Database
- **Original source:** University of Pennsylvania
- **Download:** https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip
- **Purpose in TRACKVISION:** Evaluation of pedestrian foreground segmentation using pixel-level reference masks.
- **Dataset size:** 170 RGB images and 170 corresponding pedestrian instance masks.

## 2. Original dataset structure

The original dataset contains two main directories:

```text
PennFudanPed/
├── PNGImages/
└── PedMasks/
```

- `PNGImages/` contains the pedestrian images.
- `PedMasks/` contains the corresponding instance-segmentation masks.

In the original masks, non-zero pixel values identify pedestrian instances, while zero represents the background.

## 3. Mask preparation and transformation

TRACKVISION converts the original instance masks into binary pedestrian foreground masks.

The conversion follows this operation:

```python
binary_mask = (original_mask > 0).astype("uint8")
```

The resulting mask representation is:

| Pixel value | Meaning |
|---|---|
| 0 | Background |
| 1 | Pedestrian foreground |

This transformation combines all pedestrian instances into one foreground class.

**Important:** No new manual annotations or manually drawn masks are created. The binary masks are automatically derived from the original dataset annotations.

The conversion simplifies the evaluation task to binary foreground segmentation. It does not preserve individual pedestrian instance identities.

## 4. Dataset preparation

Dataset preparation is performed using:

```powershell
python scripts/download_pennfudan.py
```

The preparation process:

1. Downloads and extracts the original dataset.
2. Reads the pedestrian images and corresponding instance masks.
3. Matches image-mask pairs.
4. Converts instance masks into binary foreground masks.
5. Creates the standardized dataset structure.
6. Generates the fixed dataset split manifest.

## 5. Fixed dataset split

TRACKVISION uses a deterministic image-level split with random seed 42.

| Subset | Number of images | Percentage |
|---|---:|---:|
| Training | 118 | 70% |
| Validation | 25 | 15% |
| Testing | 27 | 15% |
| **Total** | **170** | **100%** |

The split manifest is:

```text
data/pennfudan/splits_seed42.csv
```

This CSV file is the authoritative record of the dataset assignments.

The same split must be preserved across experiments to ensure fair comparisons. It should be version-controlled in the public repository so that other researchers can reproduce the assignments.

The reported segmentation benchmark uses the fixed 27-image test subset.

## 6. Intended use

The dataset is used to:

- Evaluate pedestrian foreground segmentation.
- Compare classical segmentation techniques.
- Evaluate a pretrained YOLO11n-seg model.
- Investigate the effect of image preprocessing.
- Conduct preprocessing ablation experiments.
- Analyze segmentation errors using reference masks.

The dataset is not used as a labelled multi-object tracking benchmark.

## 7. Known limitations

1. **Dataset size:** 170 images provide a relatively small evaluation sample.
2. **Scene diversity:** The dataset does not represent every real-world pedestrian environment or illumination condition.
3. **Binary mask conversion:** Combining instance labels removes the distinction between individual pedestrians.
4. **No tracking annotations:** The dataset does not provide the tracking ground truth required for formal IDF1, MOTA, or HOTA evaluation.
5. **Generalization:** Results obtained on Penn-Fudan should not automatically be generalized to large crowds, complex outdoor scenes, or other camera environments.
6. **Pretrained model:** YOLO11n-seg is evaluated using pretrained weights and is not fine-tuned on this dataset.

## 8. Licensing and redistribution

The dataset is obtained from its original provider.

Users should consult the original provider's terms before redistribution, publication, or commercial use.

TRACKVISION links to the original dataset source rather than redistributing the raw dataset in its GitHub repository.

## 9. Reproducibility

The following elements support reproducibility:

- Original dataset source and directory structure.
- Deterministic binary-mask conversion.
- Fixed 70/15/15 split.
- Random seed 42 for split generation.
- Version-controlled split manifest.
- Documented benchmark scripts and evaluation metrics.

**Dataset card prepared for:** TRACKVISION — Computer Vision and Image Processing Project.