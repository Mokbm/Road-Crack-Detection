"""Registry for the four classical crack detection methods."""

from src.detection import canny, combined, morphology, otsu

DETECTORS = {
    "otsu": otsu.detect_cracks,
    "canny": canny.detect_cracks,
    "morphology": morphology.detect_cracks,
    "combined": combined.detect_cracks,
}
