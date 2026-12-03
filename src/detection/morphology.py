"""Crack segmentation with morphological black-hat contrast."""

import numpy as np

from src.detection.shared import blackhat_response, grayscale, refine_mask, threshold_response


def detect_cracks(
    image: np.ndarray, *, kernel_size: int = 15, min_response: int = 20, close_size: int = 3, min_area: int = 24,
) -> np.ndarray:
    """Threshold black-hat responses and remove small foreground components."""
    raw = threshold_response(blackhat_response(grayscale(image), kernel_size), min_response)
    return refine_mask(raw, close_size, min_area)
