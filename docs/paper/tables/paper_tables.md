# TRACKVISION — quantitative results tables

All values are means over the 27-image Penn-Fudan test split. Dice and IoU: higher is better. Hausdorff: lower is better. Hausdorff values are the implementation's approximate symmetric distance-transform estimate in pixels.

## Table 1. Full preprocessing ablation

| Method | Preprocessing | Dice | IoU | Hausdorff (px) |
|---|---|---:|---:|---:|
| Otsu | raw | 0.2609 | 0.1596 | 237.84 |
| Otsu | median | 0.2493 | 0.1526 | 237.90 |
| Otsu | clahe | 0.3086 | 0.1903 | 243.60 |
| Otsu | unsharp | 0.2611 | 0.1598 | 237.87 |
| Otsu | full_pipeline | 0.2902 | 0.1776 | 243.56 |
| Watershed | raw | 0.1918 | 0.1199 | 241.74 |
| Watershed | median | 0.1822 | 0.1123 | 235.61 |
| Watershed | clahe | 0.2643 | 0.1622 | 227.95 |
| Watershed | unsharp | 0.1898 | 0.1181 | 241.70 |
| Watershed | full_pipeline | 0.2381 | 0.1455 | 236.68 |
| K-means | raw | 0.2767 | 0.1749 | 224.92 |
| K-means | median | 0.2746 | 0.1735 | 225.39 |
| K-means | clahe | 0.3201 | 0.2023 | 233.87 |
| K-means | unsharp | 0.2802 | 0.1774 | 225.77 |
| K-means | full_pipeline | 0.3067 | 0.1918 | 233.40 |
| YOLO11n-seg (person) | raw | 0.8877 | 0.8046 | 61.29 |
| YOLO11n-seg (person) | median | 0.8897 | 0.8075 | 60.88 |
| YOLO11n-seg (person) | clahe | 0.8893 | 0.8070 | 56.44 |
| YOLO11n-seg (person) | unsharp | 0.8876 | 0.8046 | 58.73 |
| YOLO11n-seg (person) | full_pipeline | 0.8828 | 0.7962 | 61.62 |

## Table 2. K-means variation across seeds 11, 22 and 33

| Preprocessing | Dice range | IoU range | Hausdorff range (px) |
|---|---:|---:|---:|
| clahe | 0.00473 | 0.00335 | 1.613 |
| full_pipeline | 0.02170 | 0.01429 | 1.648 |
| median | 0.01075 | 0.00634 | 0.246 |
| raw | 0.01430 | 0.00986 | 1.256 |
| unsharp | 0.01295 | 0.00736 | 1.537 |

## Table 3. Five lowest YOLO11n-seg Dice scores on raw images

| Image | Dice | IoU | Hausdorff (px) |
|---|---:|---:|---:|
| FudanPed00029 | 0.6724 | 0.5064 | 216.79 |
| FudanPed00008 | 0.7291 | 0.5737 | 51.98 |
| FudanPed00007 | 0.7849 | 0.6460 | 44.38 |
| FudanPed00002 | 0.7958 | 0.6608 | 39.15 |
| FudanPed00027 | 0.8522 | 0.7425 | 139.46 |
