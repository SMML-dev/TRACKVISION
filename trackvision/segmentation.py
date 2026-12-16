from __future__ import annotations
import cv2
import numpy as np


def _tidy(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def otsu_segmentation(image: np.ndarray) -> np.ndarray:
    """Classical global Otsu thresholding with automatic foreground polarity."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.bitwise_not(bright)
    h, w = gray.shape
    border = np.zeros((h, w), np.uint8)
    border[:2, :] = border[-2:, :] = 1
    border[:, :2] = border[:, -2:] = 1
    candidates = []
    for candidate in (bright, dark):
        area = float(np.mean(candidate > 0))
        border_ratio = float(np.mean(candidate[border > 0] > 0))
        # Prefer a foreground that does not fill the image border and is not vanishingly small.
        area_penalty = abs(area - 0.30)
        score = border_ratio * 2.0 + area_penalty
        if 0.005 <= area <= 0.90:
            candidates.append((score, candidate))
    chosen = min(candidates, key=lambda x: x[0])[1] if candidates else bright
    return _tidy(chosen)


def kmeans_segmentation(image: np.ndarray, seed: int = 42, clusters: int = 3) -> np.ndarray:
    """Classical colour clustering in LAB; foreground cluster(s) are selected heuristically."""
    h, w = image.shape[:2]
    scale = min(1.0, 180.0 / max(h, w))
    small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape((-1, 3)).astype(np.float32)
    cv2.setRNGSeed(int(seed))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, _ = cv2.kmeans(pixels, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    label_map = labels.reshape(lab.shape[:2])
    sh, sw = label_map.shape
    border_labels = np.concatenate([label_map[0, :], label_map[-1, :], label_map[:, 0], label_map[:, -1]])
    counts = np.bincount(label_map.ravel(), minlength=clusters).astype(float)
    border_counts = np.bincount(border_labels.ravel(), minlength=clusters).astype(float)
    border_fraction = border_counts / np.maximum(counts, 1.0)
    area_fraction = counts / label_map.size
    # The least border-connected non-tiny cluster is a practical, explicitly heuristic foreground estimate.
    valid = [i for i in range(clusters) if 0.015 <= area_fraction[i] <= 0.80]
    if not valid:
        valid = list(range(clusters))
    selected = min(valid, key=lambda i: border_fraction[i] + 0.15 * abs(area_fraction[i] - 0.25))
    mask = (label_map == selected).astype(np.uint8) * 255
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return _tidy(mask)


def watershed_segmentation(image: np.ndarray) -> np.ndarray:
    """Marker-controlled watershed seeded from an Otsu foreground estimate."""
    base = otsu_segmentation(image)
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(base, kernel, iterations=3)
    distance = cv2.distanceTransform(base, cv2.DIST_L2, 5)
    if float(distance.max()) <= 0:
        return base
    _, sure_fg = cv2.threshold(distance, 0.35 * distance.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    count, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image.copy(), markers.astype(np.int32))
    result = np.where(markers > 1, 255, 0).astype(np.uint8)
    return _tidy(result)


_YOLO_MODELS = {}

def yolo_person_segmentation(image: np.ndarray, model_name: str = "yolo11n-seg.pt", conf: float = 0.25) -> np.ndarray:
    """Pretrained COCO person instance masks, merged into a binary person mask."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -r requirements.txt") from exc
    if model_name not in _YOLO_MODELS:
        _YOLO_MODELS[model_name] = YOLO(model_name)
    model = _YOLO_MODELS[model_name]
    result = model.predict(image, classes=[0], conf=conf, verbose=False)[0]
    h, w = image.shape[:2]
    combined = np.zeros((h, w), np.uint8)
    if result.masks is not None:
        for mask in result.masks.data.cpu().numpy():
            resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            combined[resized >= 0.5] = 255
    return combined
