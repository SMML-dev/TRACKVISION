from __future__ import annotations
import cv2
import numpy as np


def median_denoise(image: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Median spatial filter: removes impulse noise while preserving many edges."""
    kernel = max(3, int(kernel) | 1)
    return cv2.medianBlur(image, kernel)


def clahe_enhance(image: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE on the L channel in LAB; local contrast enhancement."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def unsharp_mask(image: np.ndarray, amount: float = 0.5, sigma: float = 1.0) -> np.ndarray:
    """Sharpen fine boundaries by adding a scaled high-frequency residual."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def fft_gaussian_lowpass(image: np.ndarray, cutoff: float = 0.12) -> np.ndarray:
    """Gaussian low-pass in the frequency domain (Module 3 transform-mask-inverse recipe)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    distance2 = fx * fx + fy * fy
    mask = np.exp(-distance2 / (2.0 * cutoff * cutoff)).astype(np.float32)
    spectrum = np.fft.fft2(gray)
    filtered = np.fft.ifft2(spectrum * mask).real
    filtered = np.clip(filtered, 0, 255).astype(np.uint8)
    return cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)


def preprocess(image: np.ndarray, steps: list[str] | tuple[str, ...]) -> np.ndarray:
    out = image.copy()
    for step in steps:
        if step == "Median denoising":
            out = median_denoise(out)
        elif step == "CLAHE":
            out = clahe_enhance(out)
        elif step == "Unsharp masking":
            out = unsharp_mask(out)
        elif step == "FFT Gaussian low-pass":
            out = fft_gaussian_lowpass(out)
    return out


def quality_stats(image: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "Mean brightness": float(np.mean(gray)),
        "Contrast (std dev)": float(np.std(gray)),
        "Sharpness (Laplacian variance)": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }
