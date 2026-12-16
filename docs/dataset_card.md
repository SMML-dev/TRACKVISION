# TRACKVISION dataset card — Penn-Fudan Pedestrian Database

- **Source:** Penn-Fudan Pedestrian Database (Wang, Shi, Song and Shen, 2007).
- **Contents:** 170 pedestrian RGB images and pixel-level instance masks; 345 labelled pedestrian instances.
- **Task evaluated:** binary pedestrian foreground segmentation.
- **Mask conversion:** original instance mask values greater than zero are mapped to foreground 1; background is 0. Individual pedestrian IDs are not retained in the evaluation mask.
- **Split:** 118 training, 25 validation and 27 test images, generated deterministically using seed 42.
- **Manifest:** `data/pennfudan/splits_seed42.csv`.
- **Evaluation:** Dice, IoU and approximate symmetric distance-transform Hausdorff distance in pixels.
- **Known limitations:** small dataset; limited scene diversity; binary conversion discards instance separation; not a dedicated multi-object tracking dataset.
- **Use:** course research and reproducible educational segmentation comparison.
- **Source page:** https://www.cis.upenn.edu/~jshi/ped_html/
