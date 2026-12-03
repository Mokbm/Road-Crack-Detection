"""Exact pixel-level scoring and detector-only timing."""

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from src.dataset import Pair
from src.detection import DETECTORS, canny
from src.utils import output_file
from src.visualization import save_comparison, save_prediction

Parameters = dict[str, Any]
Configurations = dict[str, tuple[str, Parameters]]
SCORES = ("precision", "recall", "f1", "iou")


@dataclass(frozen=True)
class PixelCounts:
    """Confusion counts with crack pixels as the positive class."""

    tp: int
    fp: int
    tn: int
    fn: int

    def scores(self) -> dict[str, float]:
        def ratio(numerator: int, denominator: int) -> float:
            return numerator / denominator if denominator else 0.0

        return {
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "iou": ratio(self.tp, self.tp + self.fp + self.fn),
        }


def pixel_counts(prediction: np.ndarray, truth: np.ndarray) -> PixelCounts:
    """Count exact matches in two 2D masks, accepting bool, 0/1, or 0/255."""
    if prediction.ndim != 2 or truth.ndim != 2 or prediction.shape != truth.shape:
        raise ValueError(f"Expected matching 2D masks, got {prediction.shape} and {truth.shape}")
    if not np.isin(prediction, [0, 1, 255]).all() or not np.isin(truth, [0, 1, 255]).all():
        raise ValueError("Binary masks must use values 0, 1, or 255")
    predicted, expected = prediction != 0, truth != 0
    tp = int(np.count_nonzero(predicted & expected))
    fp = int(np.count_nonzero(predicted)) - tp
    fn = int(np.count_nonzero(expected)) - tp
    return PixelCounts(tp=tp, fp=fp, tn=truth.size - tp - fp - fn, fn=fn)


def run_detector(method: str, image: np.ndarray, params: Parameters) -> tuple[np.ndarray, np.ndarray | None]:
    """Dispatch one detector, retaining Canny's raw output for export."""
    if method == "canny":
        return canny.detect_with_edges(image, **params)
    return DETECTORS[method](image, **params), None


def score_dataset(
    pairs: list[Pair], configurations: Configurations, *, artifacts: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each configuration on the same images and optionally save predictions."""
    if not pairs or not configurations:
        raise ValueError("Evaluation requires at least one image and one detector")
    rows = []
    for index, pair in enumerate(pairs):
        image, truth = pair.load()
        predictions = {}
        for name, (method, params) in configurations.items():
            start = perf_counter()
            mask, edges = run_detector(method, image, params)
            elapsed = (perf_counter() - start) * 1_000
            counts = pixel_counts(mask, truth)
            rows.append({
                "image_id": pair.id, "configuration": name, "method": method,
                **asdict(counts), **counts.scores(), "processing_ms": elapsed,
            })
            if artifacts is not None:
                save_prediction(artifacts, pair.id, name, image, mask, edges)
                predictions[name] = mask
        if artifacts is not None and index == 0:
            save_comparison(output_file(artifacts, "comparisons", f"{pair.id}.png"), image, predictions, truth)
    per_image = pd.DataFrame(rows)
    return per_image, aggregate(per_image)


def aggregate(per_image: pd.DataFrame) -> pd.DataFrame:
    """Report micro scores from summed counts and macro scores from image-level means."""
    summary = []
    for (name, method), group in per_image.groupby(["configuration", "method"], sort=False):
        counts = PixelCounts(**{key: int(group[key].sum()) for key in ("tp", "fp", "tn", "fn")})
        summary.append({
            "configuration": name, "method": method, "images": len(group), **asdict(counts),
            **{f"micro_{key}": value for key, value in counts.scores().items()},
            **{f"macro_{key}": float(group[key].mean()) for key in SCORES},
            "mean_ms": float(group["processing_ms"].mean()),
            "total_ms": float(group["processing_ms"].sum()),
        })
    return pd.DataFrame(summary)


def save_metrics(output: Path, per_image: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Write score tables without rounding the underlying measurements."""
    per_image.to_csv(output_file(output, "metrics", "per_image.csv"), index=False)
    summary.to_csv(output_file(output, "metrics", "summary.csv"), index=False)
