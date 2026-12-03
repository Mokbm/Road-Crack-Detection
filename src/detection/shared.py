"""Image and mask operations shared by the classical detectors."""

import cv2
import numpy as np


def grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an original uint8 BGR photograph to a temporary grayscale array."""
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Expected a nonempty uint8 BGR photograph")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ellipse(size: int) -> np.ndarray:
    if size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def blackhat_response(gray: np.ndarray, kernel_size: int, fine_kernel_size: int = 0) -> np.ndarray:
    """Measure local darkness and optionally blend a second, finer scale."""
    coarse = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ellipse(kernel_size))
    if fine_kernel_size == 0:
        return coarse
    if not 0 < fine_kernel_size < kernel_size:
        raise ValueError("Fine kernel size must be smaller than the main kernel size")
    fine = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ellipse(fine_kernel_size))
    return cv2.addWeighted(fine, 0.45, coarse, 0.55, 0)


def threshold_response(
    response: np.ndarray, min_response: int, *, mode: str = "fixed", percentile: float = 0.94, otsu_scale: float = 2.0,
) -> np.ndarray:
    """Segment a response using a fixed floor and optional image-dependent threshold."""
    if not 1 <= min_response <= 255:
        raise ValueError("Minimum black-hat response must be between 1 and 255")
    threshold = min_response
    if mode in {"percentile", "local"}:
        if not 0 < percentile < 1:
            raise ValueError("Response percentile must be strictly between 0 and 1")
        if mode == "local":
            response = cv2.subtract(response, cv2.blur(response, (31, 31)))
        counts = np.bincount(response.ravel(), minlength=256)
        threshold = max(threshold, int(np.searchsorted(counts.cumsum(), percentile * response.size)))
    elif mode == "otsu":
        if not 0 < otsu_scale <= 5:
            raise ValueError("Otsu scale must be positive and at most 5")
        level, _ = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        threshold = max(threshold, int(level * otsu_scale))
    elif mode != "fixed":
        raise ValueError("Threshold mode must be fixed, percentile, local, or otsu")
    return cv2.inRange(response, threshold, 255)


def refine_mask(mask: np.ndarray, close_size: int, min_area: int, min_elongation: float = 0.0) -> np.ndarray:
    """Bridge gaps and retain large components or, optionally, smaller elongated ones."""
    if min_area < 1:
        raise ValueError("Minimum area must be positive")
    if min_elongation != 0 and not min_elongation >= 1:
        raise ValueError("Minimum elongation must be zero (disabled) or at least one")
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(close_size))
    if min_area == 1 and min_elongation == 0:
        return closed
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= min_area
    if min_elongation:
        keep = areas >= 2 * min_area
        candidates = (areas >= max(1, min_area // 3)) & ~keep
        candidates[0] = False
        if candidates.any():
            keep |= _elongated_components(labels, stats, candidates, min_elongation)
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


def _elongated_components(
    labels: np.ndarray, stats: np.ndarray, candidates: np.ndarray, min_elongation: float,
) -> np.ndarray:
    y, x = np.nonzero(candidates[labels])
    ids = labels[y, x]
    x = x - stats[ids, cv2.CC_STAT_LEFT]
    y = y - stats[ids, cv2.CC_STAT_TOP]
    count = stats[:, cv2.CC_STAT_AREA].clip(min=1)

    def sums(weights: np.ndarray) -> np.ndarray:
        return np.bincount(ids, weights=weights, minlength=len(stats))

    mean_x, mean_y = sums(x) / count, sums(y) / count
    var_x = sums(x * x) / count - mean_x**2
    var_y = sums(y * y) / count - mean_y**2
    cov = sums(x * y) / count - mean_x * mean_y
    # Compare principal-axis spreads with a half-pixel variance floor for thin lines.
    spread = np.hypot(var_x - var_y, 2 * cov)
    trace = var_x + var_y + 1
    return candidates & (trace + spread >= min_elongation**2 * (trace - spread))
