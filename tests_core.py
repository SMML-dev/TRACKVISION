"""Fast dependency-light smoke tests: python tests_core.py"""
import unittest
import tempfile
from pathlib import Path
import cv2
import numpy as np
from trackvision.processing import preprocess, quality_stats
from trackvision.segmentation import otsu_segmentation, kmeans_segmentation, watershed_segmentation
from trackvision.metrics import binary_metrics
from trackvision.dataset import create_fixed_split, read_split

class TrackVisionCoreTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 100, 3), dtype=np.uint8)
        cv2.rectangle(self.image, (30, 10), (70, 110), (220, 220, 220), -1)

    def test_preprocessing_preserves_shape_and_dtype(self):
        for step in ["Median denoising", "CLAHE", "Unsharp masking", "FFT Gaussian low-pass"]:
            result = preprocess(self.image, [step])
            self.assertEqual(result.shape, self.image.shape)
            self.assertEqual(result.dtype, np.uint8)

    def test_classical_segmenters_return_binary_masks(self):
        for method in [otsu_segmentation, kmeans_segmentation, watershed_segmentation]:
            mask = method(self.image)
            self.assertEqual(mask.shape, self.image.shape[:2])
            self.assertTrue(set(np.unique(mask)).issubset({0, 255}))

    def test_metrics_perfect_match(self):
        mask = np.zeros((20, 20), np.uint8); mask[4:15, 5:16] = 255
        scores = binary_metrics(mask, mask)
        self.assertEqual(scores["Dice"], 1.0)
        self.assertEqual(scores["IoU"], 1.0)
        self.assertEqual(scores["Hausdorff (px)"], 0.0)

    def test_fixed_split_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pairs = []
            for i in range(100):
                image = root / f"img_{i:03}.png"; mask = root / f"img_{i:03}_mask.png"
                image.touch(); mask.touch(); pairs.append((image, mask))
            a, b = root / "a.csv", root / "b.csv"
            create_fixed_split(pairs, a, seed=42); create_fixed_split(pairs, b, seed=42)
            self.assertEqual(read_split(a), read_split(b))
            self.assertEqual(len(read_split(a)), 100)

if __name__ == "__main__": unittest.main(verbosity=2)
