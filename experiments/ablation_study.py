"""Experiment B: paired test comparisons with one combined step toggled at a time."""

from pathlib import Path

import pandas as pd

from src.dataset import Pair
from src.evaluation import Parameters, save_metrics, score_dataset
from src.utils import output_file
from src.visualization import save_score_chart


def run(test: list[Pair], params: Parameters, output: Path) -> pd.DataFrame:
    """Hold the selected parameters fixed and measure each step's contribution."""
    configs = {"full": ("combined", params)}
    for step in ("denoise", "contrast", "refine"):
        enabled = params[step]
        direction = "without" if enabled else "with"
        configs[f"{direction}_{step}"] = ("combined", {**params, step: not enabled})
    per_image, summary = score_dataset(test, configs)
    for metric in ("micro_f1", "micro_iou", "fp", "fn"):
        summary[f"delta_{metric}_vs_full"] = summary[metric] - summary.loc[0, metric]
    save_metrics(output, per_image, summary)
    save_score_chart(output_file(output, "charts", "ablation.png"), summary, "Combined pipeline ablation | Test split", show_fp=True)
    return summary
