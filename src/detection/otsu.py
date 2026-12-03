"""Global threshold baseline for dark crack candidates."""

import cv2
import numpy as np

from src.detection.shared import grayscale


def detect_cracks(image: np.ndarray, *, offset: int = 0) -> np.ndarray:
    """Return the dark pixels of an original BGR photograph as a uint8 mask."""
    gray = grayscale(image)
    if int(gray.min()) == int(gray.max()):
        return np.zeros_like(gray)
    cut, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if offset:
        cut = float(np.clip(cut + offset, -1, 255))
        _, mask = cv2.threshold(gray, cut, 255, cv2.THRESH_BINARY_INV)
    return mask
