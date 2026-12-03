"""Experiment A: comparison of validation-selected detectors on a common test set."""

from pathlib import Path

import pandas as pd

from src.dataset import Pair
from src.evaluation import Configurations, save_metrics, score_dataset
from src.utils import output_file
from src.visualization import save_score_chart


def run(test: list[Pair], selected: Configurations, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save test predictions, timing, comparison figure, CSVs, and charts."""
    per_image, summary = score_dataset(test, selected, artifacts=output)
    save_metrics(output, per_image, summary)
    save_score_chart(output_file(output, "charts", "comparison.png"), summary, "Detector comparison | Test split")
    return per_image, summary
