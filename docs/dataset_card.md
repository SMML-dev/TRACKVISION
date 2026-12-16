# Dataset card — Penn-Fudan pedestrian segmentation

**Dataset:** Penn-Fudan Pedestrian Database.  
**Purpose in TRACKVISION:** image-level pedestrian segmentation evaluation with pixel-level reference masks.  
**Download:** https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip  
**Documented structure:** `PNGImages/` for RGB images and `PedMasks/` for instance masks. Each non-zero mask label identifies a pedestrian instance; TRACKVISION converts all non-zero labels into a binary pedestrian foreground mask for this evaluation.  
**Preparation:** `python scripts/download_pennfudan.py`.  
**Split:** deterministic 70/15/15 image-level split using seed 42; the generated `splits_seed42.csv` is the authoritative manifest. Commit this file after generation.  
**Mask generation:** no new manual masks are created. The binary masks are derived from the supplied instance masks by `mask > 0`.  
**Known limitations:** small dataset; scene diversity and severe occlusions are limited; combining instances into a binary mask removes instance identity; not a tracking benchmark.  
**Licence / use:** check the dataset provider's terms before redistribution or publication. The project repository should link to the original source rather than re-host the dataset.
