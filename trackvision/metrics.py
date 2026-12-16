from __future__ import annotations
import cv2
import numpy as np


def binary_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    pred = prediction > 0
    gt = ground_truth > 0
    if pred.shape != gt.shape:
        pred = cv2.resize(pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    intersection = int(np.logical_and(pred, gt).sum())
    p_sum, g_sum = int(pred.sum()), int(gt.sum())
    union = int(np.logical_or(pred, gt).sum())
    dice = (2.0 * intersection) / (p_sum + g_sum) if (p_sum + g_sum) else 1.0
    iou = intersection / union if union else 1.0
    if not pred.any() and not gt.any():
        hausdorff = 0.0
    elif not pred.any() or not gt.any():
        hausdorff = float("inf")
    else:
        # Symmetric Hausdorff distance in pixels, calculated with distance transforms.
        dt_gt = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3)
        dt_pred = cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, 3)
        hausdorff = float(max(dt_gt[pred].max(), dt_pred[gt].max()))
    return {"Dice": float(dice), "IoU": float(iou), "Hausdorff (px)": hausdorff}
