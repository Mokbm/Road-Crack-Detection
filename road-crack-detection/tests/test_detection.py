import cv2
import numpy as np
import pytest

from src.detection import DETECTORS, canny, combined
from src.detection.shared import refine_mask
from src.utils import read_image
from src.visualization import overlay


@pytest.mark.parametrize("method", DETECTORS.values(), ids=DETECTORS)
def test_real_photo_shape_binary_and_deterministic(real_photo_path, method):
    image = read_image(real_photo_path)
    original = image.copy()
    mask = method(image)
    assert mask.shape == image.shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    np.testing.assert_array_equal(mask, method(image))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("method", DETECTORS.values(), ids=DETECTORS)
def test_uniform_photo_has_no_cracks(method):
    image = np.full((50, 80, 3), 128, dtype=np.uint8)
    assert not np.any(method(image))


def test_canny_edges_and_reconstruction_are_distinct(real_photo_path):
    image = read_image(real_photo_path)
    regions, edges = canny.detect_with_edges(image)
    assert edges.shape == regions.shape == image.shape[:2]
    assert edges.dtype == regions.dtype == np.uint8
    assert set(np.unique(edges)) == {0, 255}
    assert not np.array_equal(edges, regions)
    np.testing.assert_array_equal(canny.detect_cracks(image), regions)


def test_combined_toggles_and_overlay(real_photo_path):
    image = read_image(real_photo_path)
    original = image.copy()
    enabled = {"denoise": True, "contrast": True, "refine": True}
    full = combined.detect_cracks(image, **enabled)
    for key in ("denoise", "contrast", "refine"):
        assert not np.array_equal(full, combined.detect_cracks(image, **(enabled | {key: False})))
    painted = overlay(image, full)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(painted[full == 0], image[full == 0])
    assert np.any(cv2.absdiff(painted, image))


def test_shape_filter_preserves_a_thin_diagonal():
    mask = np.zeros((32, 32), dtype=np.uint8)
    cv2.line(mask, (2, 2), (13, 13), 255)
    mask[20:24, 20:24] = 255
    assert not refine_mask(mask, close_size=1, min_area=24).any()
    elongated = refine_mask(mask, close_size=1, min_area=24, min_elongation=2.0)
    assert np.count_nonzero(elongated) == 12
    assert elongated[10, 10] == 255 and elongated[21, 21] == 0
