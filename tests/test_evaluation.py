import numpy as np
import pandas as pd
import pytest

from src.evaluation import PixelCounts, aggregate, pixel_counts


def test_known_counts_and_scores():
    prediction = np.array([[255, 255, 0], [1, 0, 0]])
    truth = np.array([[1, 0, 1], [1, 0, 1]])
    counts = pixel_counts(prediction, truth)
    assert counts == PixelCounts(tp=2, fp=1, tn=1, fn=2)
    assert counts.scores() == pytest.approx({"precision": 2 / 3, "recall": 1 / 2, "f1": 4 / 7, "iou": 2 / 5})


def test_empty_and_full_foreground():
    empty = np.zeros((2, 3), dtype=np.uint8)
    full = np.ones((2, 3), dtype=bool)
    zeros = dict.fromkeys(("precision", "recall", "f1", "iou"), 0.0)
    assert pixel_counts(empty, empty) == PixelCounts(tp=0, fp=0, tn=6, fn=0)
    assert pixel_counts(empty, empty).scores() == zeros
    assert pixel_counts(full, full).scores() == dict.fromkeys(zeros, 1.0)
    assert pixel_counts(full, empty) == PixelCounts(tp=0, fp=6, tn=0, fn=0)
    assert pixel_counts(empty, full) == PixelCounts(tp=0, fp=0, tn=0, fn=6)


def test_reject_mismatched_and_nonbinary_masks():
    with pytest.raises(ValueError, match="matching 2D masks"):
        pixel_counts(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="Binary masks"):
        pixel_counts(np.array([[2]]), np.array([[0]]))


def test_aggregate_micro_and_macro():
    rows = pd.DataFrame([
        {"configuration": "otsu", "method": "otsu", "tp": 1, "fp": 0, "tn": 15, "fn": 0,
         "precision": 1.0, "recall": 1.0, "f1": 1.0, "iou": 1.0, "processing_ms": 2.0},
        {"configuration": "otsu", "method": "otsu", "tp": 0, "fp": 4, "tn": 4, "fn": 8,
         "precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0, "processing_ms": 4.0},
    ])
    result = aggregate(rows).iloc[0]
    assert result["images"] == 2
    assert result["micro_f1"] == pytest.approx(2 / 14)
    assert result["macro_f1"] == 0.5
    assert result["mean_ms"] == 3.0
