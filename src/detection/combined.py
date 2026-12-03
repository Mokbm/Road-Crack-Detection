"""Configurable classical pipeline for dark crack segmentation."""

import cv2
import numpy as np

from src.detection.shared import blackhat_response, grayscale, refine_mask, threshold_response

LEGACY_PARAMETERS = {
    "denoise": True, "contrast": True, "refine": True, "filter_size": 5, "filter_sigma": 20.0,
    "filter_kind": "bilateral", "clip_limit": 2.0, "kernel_size": 19, "fine_kernel_size": 0,
    "min_response": 23, "threshold_mode": "fixed", "close_size": 3, "min_area": 32, "min_elongation": 0.0,
}
OPTIMIZATION_OPTIONS = {"filter_kind", "fine_kernel_size", "threshold_mode", "percentile", "otsu_scale", "min_elongation"}


def detect_cracks(
    image: np.ndarray, *, denoise: bool = True, contrast: bool = False, refine: bool = True,
    filter_size: int = 5, filter_sigma: float = 20.0, filter_kind: str = "gaussian", clip_limit: float = 2.0,
    kernel_size: int = 27, fine_kernel_size: int = 9, min_response: int = 6,
    threshold_mode: str = "local", percentile: float = 0.94, otsu_scale: float = 2.0,
    close_size: int = 3, min_area: int = 96, min_elongation: float = 0.0,
) -> np.ndarray:
    """Segment dark cracks with configurable smoothing, black hat, and mask cleanup."""
    gray = grayscale(image)
    if denoise:
        if filter_size < 1 or filter_size % 2 == 0:
            raise ValueError("Filter size must be a positive odd integer")
        if filter_kind == "gaussian":
            gray = cv2.GaussianBlur(gray, (filter_size, filter_size), 0)
        elif filter_kind == "bilateral" and filter_sigma > 0:
            gray = cv2.bilateralFilter(gray, filter_size, filter_sigma, filter_size)
        else:
            raise ValueError("Use Gaussian filtering or bilateral filtering with a positive sigma")
    if contrast:
        if not clip_limit > 0:
            raise ValueError("CLAHE clip limit must be positive")
        gray = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(gray)
    response = blackhat_response(gray, kernel_size, fine_kernel_size)
    mask = threshold_response(response, min_response, mode=threshold_mode, percentile=percentile, otsu_scale=otsu_scale)
    return refine_mask(mask, close_size, min_area, min_elongation) if refine else mask
