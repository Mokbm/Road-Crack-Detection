"""Run each experiment with a single split manifest and fixed validation settings."""

from pathlib import Path

import pandas as pd

from experiments import ablation_study, compare_methods, failure_analysis, parameter_analysis
from src.dataset import Dataset
from src.utils import output_file


def run(
    dataset: Dataset, splits: dict[str, list[str]], output: Path, study: str = "all",
) -> dict[str, pd.DataFrame]:
    """Select parameters on validation data before evaluating on test data."""
    development = [dataset.pairs[key] for key in splits["development"]]
    validation = [dataset.pairs[key] for key in splits["validation"]]
    selected = parameter_analysis.run(development, validation, output_file(output, "parameter_analysis"))
    if study == "parameters":
        return {}
    test = [dataset.pairs[key] for key in splits["test"]]
    tables = {}
    if study in {"all", "comparison", "failures"}:
        comparison = output_file(output, "comparison")
        per_image, tables["Comparison"] = compare_methods.run(test, selected, comparison)
        if study in {"all", "failures"}:
            hashes = {record["id"]: (record["image_sha256"], record["mask_sha256"]) for record in dataset.records}
            failure_analysis.run(test, per_image, selected, hashes, comparison, output_file(output, "failure_analysis"))
    if study in {"all", "ablation"}:
        tables["Ablation"] = ablation_study.run(test, selected["combined"][1], output_file(output, "ablation"))
    return tables
