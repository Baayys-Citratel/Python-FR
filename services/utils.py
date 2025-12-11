"""
Utility helpers for the Face Recognition microservice.
- Image normalization helpers (ensure uint8 images for MediaPipe/OpenCV)
- Small numeric helpers (clamp, safe division)

This module is intentionally small and dependency-free.
"""
from typing import Tuple
import numpy as np


def ensure_uint8_image(img: np.ndarray) -> np.ndarray:
    """Ensure an image array is dtype=uint8 and values in 0..255.

    - If floating and max <= 1.0, assume range [0,1] and scale to 0..255.
    - If floating and max > 1.0, clip to 0..255 and cast.
    - If integer but not uint8, cast to uint8.

    Returns a view/copy that is np.uint8.
    """
    if img.dtype == np.uint8:
        return img

    if np.issubdtype(img.dtype, np.floating):
        # Protect against empty arrays
        if img.size == 0:
            return img.astype(np.uint8)
        maxv = float(np.nanmax(img)) if img.size else 0.0
        if maxv <= 1.0:
            res = (img * 255.0).round()
            return np.clip(res, 0, 255).astype(np.uint8)
        else:
            return np.clip(img, 0, 255).astype(np.uint8)

    # For other integer dtypes, just cast
    return img.astype(np.uint8)


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp value between minimum and maximum."""
    return max(minimum, min(value, maximum))


def safe_divide(a: float, b: float, eps: float = 1e-6) -> float:
    """Divide a by b safely, returning 0.0 if |b| <= eps."""
    if abs(b) <= eps:
        return 0.0
    return a / b
