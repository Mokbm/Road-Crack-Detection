"""Display original images, masks, overlays, and pixel-level errors in saved figures."""

from pathlib import Path

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.utils import output_file, write_png


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Render crack pixels in red on a copy of the original BGR image."""
    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions must match")
    result = image.copy()
    positive = mask != 0
    result[positive] = np.rint(image[positive] * 0.3 + np.array([0, 0, 255]) * 0.7).astype(np.uint8)
    return result


def _panel(axis, array: np.ndarray, title: str) -> None:
    if array.ndim == 2:
        axis.imshow(array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        axis.imshow(cv2.cvtColor(array, cv2.COLOR_BGR2RGB), interpolation="nearest")
    axis.set_title(title)
    axis.set_axis_off()


def _figure(rows: int, cols: int) -> tuple[Figure, np.ndarray]:
    figure = Figure(figsize=(3.4 * cols, 2.5 * rows), layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.subplots(rows, cols, squeeze=False)


def save_samples(path: Path, samples: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
    """Save original and ground-truth pairs side by side."""
    figure, axes = _figure(len(samples), 2)
    for row, (image_id, image, truth) in zip(axes, samples):
        _panel(row[0], image, f"{image_id} | Original")
        _panel(row[1], truth, "Ground truth")
    figure.savefig(path, dpi=160)


def save_comparison(
    path: Path, image: np.ndarray, predictions: dict[str, np.ndarray], truth: np.ndarray | None = None,
) -> None:
    """Show the original, optional ground truth, and mask/overlay for each method."""
    figure, axes = _figure(len(predictions) + 1, 2)
    _panel(axes[0, 0], image, "Original")
    axes[0, 1].set_axis_off()
    if truth is not None:
        _panel(axes[0, 1], truth, "Ground truth")
    for row, (method, mask) in zip(axes[1:], predictions.items()):
        _panel(row[0], mask, f"{method} | Predicted mask")
        _panel(row[1], overlay(image, mask), f"{method} | Overlay")
    figure.savefig(path, dpi=160)


def save_prediction(
    output: Path, image_id: str, method: str, image: np.ndarray, mask: np.ndarray, edges: np.ndarray | None = None,
) -> None:
    """Export original-resolution mask, overlay, and optional raw edge PNGs."""
    write_png(output_file(output, "masks", method, f"{image_id}.png"), mask)
    write_png(output_file(output, "overlays", method, f"{image_id}.png"), overlay(image, mask))
    if edges is not None:
        write_png(output_file(output, "edges", method, f"{image_id}.png"), edges)


def save_failure(path: Path, image: np.ndarray, truth: np.ndarray, mask: np.ndarray, title: str) -> None:
    """Save the original, truth, prediction, and a color-coded confusion overlay."""
    predicted, expected = mask != 0, truth != 0
    diagnostic = np.rint(image * 0.55).astype(np.uint8)
    diagnostic[predicted & expected] = (50, 220, 50)
    diagnostic[predicted & ~expected] = (40, 40, 255)
    diagnostic[~predicted & expected] = (255, 180, 40)
    figure, axes = _figure(2, 2)
    figure.suptitle(title)
    _panel(axes[0, 0], image, "Original")
    _panel(axes[0, 1], truth, "Ground truth")
    _panel(axes[1, 0], mask, "Predicted mask")
    _panel(axes[1, 1], diagnostic, "TP green | FP red | FN blue")
    figure.savefig(path, dpi=175)


def save_score_chart(path: Path, summary: pd.DataFrame, title: str, *, show_fp: bool = False) -> None:
    """Compare exact pixel scores and detector timings for the same images."""
    lower_panels = 2 if show_fp else 1
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, lower_panels, height_ratios=(1.5, 1))
    names = summary["configuration"].str.replace("_", " ")
    x = np.arange(len(names))
    scores = figure.add_subplot(grid[0, :])
    colors = ("#286c91", "#ca7638", "#298675", "#764794")
    for i, metric in enumerate(("precision", "recall", "f1", "iou")):
        scores.bar(x + (i - 1.5) * 0.2, summary[f"micro_{metric}"], width=0.19, label=metric, color=colors[i])
    scores.set_xticks(x, names)
    scores.set_ylim(0, 1)
    scores.set_ylabel("Micro score")
    scores.legend(ncols=4, loc="upper right")
    scores.grid(axis="y", alpha=0.3)
    timing = figure.add_subplot(grid[1, 0])
    timing.bar(x, summary["mean_ms"], width=0.63, color=colors[0])
    timing.set_xticks(x, names)
    timing.set_ylabel("Mean detection time (ms/image)")
    if show_fp:
        errors = figure.add_subplot(grid[1, 1])
        errors.bar(x, summary["fp"], width=0.63, color=colors[1])
        errors.set_xticks(x, names)
        errors.set_ylabel("False-positive pixels")
        errors.ticklabel_format(axis="y", style="plain")
    figure.suptitle(title)
    figure.savefig(path, dpi=160)


def save_sensitivity_chart(
    path: Path, summary: pd.DataFrame, configurations: dict, axes_by_method: dict[str, tuple[str, ...]],
) -> None:
    """Plot the best validation F1 at each plotted setting over remaining settings."""
    figure, axes = _figure(len(axes_by_method), max(map(len, axes_by_method.values())))
    indexed = summary.set_index("configuration")
    for row, (method, keys) in zip(axes, axes_by_method.items()):
        for axis in row:
            axis.set_axis_off()
        for axis, key in zip(row, keys):
            by_value = {}
            for name, (candidate, params) in configurations.items():
                if candidate != method:
                    continue
                setting = (params["low"], params["high"]) if key == "thresholds" else params.get(key)
                if setting is None:
                    continue
                score = indexed.loc[name, "micro_f1"]
                by_value[setting] = max(score, by_value.get(setting, 0.0))
            settings = sorted(by_value)
            axis.set_axis_on()
            axis.plot(range(len(settings)), [by_value[value] for value in settings], "o-", color="#286c91")
            axis.set_xticks(range(len(settings)), [str(value) for value in settings], fontsize=8)
            axis.set_title(f"{method} | {key.replace('_', ' ')}", fontsize=10)
            axis.set_ylabel("Micro F1")
            axis.grid(axis="y", alpha=0.3)
    figure.suptitle("Validation sensitivity | Best F1 over the other settings")
    figure.savefig(path, dpi=160)
