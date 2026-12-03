"""Canny boundaries and a separate approximation of dark crack regions."""

import cv2
import numpy as np

from src.detection.shared import ellipse, grayscale, refine_mask


def detect_with_edges(
    image: np.ndarray, *, low: int = 30, high: int = 90, blur_size: int = 5,
    edge_radius: int = 3, min_darkness: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (region mask, raw edges), using locally dark pixels near the edges."""
    if not 0 <= low < high <= 255:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255")
    if blur_size < 1 or blur_size % 2 == 0 or edge_radius < 1 or not 1 <= min_darkness <= 255:
        raise ValueError("Canny requires an odd blur size, positive edge radius and darkness in [1, 255]")
    gray = grayscale(image)
    blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    edges = cv2.Canny(blurred, low, high, L2gradient=True)
    near_edge = cv2.dilate(edges, ellipse(2 * edge_radius + 1))
    background = cv2.GaussianBlur(gray, (15, 15), 0)
    darkness = cv2.subtract(background, gray)
    candidates = cv2.bitwise_and(near_edge, cv2.inRange(darkness, min_darkness, 255))
    return refine_mask(candidates, close_size=3, min_area=12), edges


def detect_cracks(
    image: np.ndarray, *, low: int = 30, high: int = 90, blur_size: int = 5,
    edge_radius: int = 3, min_darkness: int = 5,
) -> np.ndarray:
    """Return the reconstructed crack region mask of an original BGR photograph."""
    mask, _ = detect_with_edges(
        image, low=low, high=high, blur_size=blur_size, edge_radius=edge_radius, min_darkness=min_darkness,
    )
    return mask
