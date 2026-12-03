"""Experiment C: validation-only parameter grids and deterministic selection."""

from itertools import product
import json
from pathlib import Path

import pandas as pd

from src.dataset import Pair
from src.detection.combined import LEGACY_PARAMETERS
from src.evaluation import Configurations, Parameters, save_metrics, score_dataset
from src.utils import output_file
from src.visualization import save_sensitivity_chart

SENSITIVITY_AXES = {
    "canny": ("thresholds", "blur_size", "min_darkness"),
    "morphology": ("kernel_size", "min_response"),
    "combined": ("kernel_size", "percentile", "filter_size"),
}

ORIGINAL_COMBINED = {**LEGACY_PARAMETERS, "filter_size": 3, "min_response": 100}


def _combined_grid() -> tuple[Configurations, dict[str, str]]:
    """Reproduce the development-screened alternatives and isolate each proposed change."""
    tuned = {**ORIGINAL_COMBINED, "contrast": False, "filter_kind": "gaussian", "min_response": 6, "min_area": 64}
    variants: dict[str, list[Parameters]] = {
        "original": [ORIGINAL_COMBINED],
        "multi_scale": [
            {**ORIGINAL_COMBINED, "kernel_size": k, "fine_kernel_size": f, "min_response": threshold}
            for (k, f), threshold in product([(19, 5), (19, 9), (27, 9)], [65, 85, 100])
        ],
        "adaptive_threshold": [
            {**ORIGINAL_COMBINED, "threshold_mode": mode, "min_response": 6, "percentile": percentile}
            for mode, percentile in product(["percentile", "local"], [0.92, 0.94, 0.96, 0.97])
        ] + [
            {**ORIGINAL_COMBINED, "threshold_mode": "otsu", "min_response": 6, "otsu_scale": scale}
            for scale in (1.6, 2.0)
        ],
        "component_shape": [
            {**ORIGINAL_COMBINED, "min_area": area, "min_elongation": elongation}
            for area, elongation in product([32, 64], [1.5, 2.0, 2.5])
        ],
        "joint": [
            {**tuned, "kernel_size": k, "fine_kernel_size": f, "filter_size": size, "min_area": area,
             "threshold_mode": "local", "percentile": percentile}
            for (k, f), size, area, percentile in product(
                [(19, 0), (19, 5), (27, 0), (27, 9)], [3, 5], [48, 64, 96], [0.94, 0.95],
            )
        ] + [
            {**tuned, "kernel_size": 27, "fine_kernel_size": 9, "filter_size": size, "min_area": area,
             "threshold_mode": "percentile", "percentile": percentile, "min_elongation": elongation}
            for size, (area, percentile, elongation) in product([3, 5], [(40, 0.965, 0.0), (64, 0.97, 2.0)])
        ] + [
            {**tuned, "kernel_size": 27, "fine_kernel_size": 9, "threshold_mode": "otsu", "min_elongation": 2.0,
             "otsu_scale": 2.0},
            {**tuned, "kernel_size": 27, "fine_kernel_size": 9, "threshold_mode": "local", "percentile": 0.94,
             "min_elongation": 2.0},
            {**tuned, "kernel_size": 27, "fine_kernel_size": 9, "threshold_mode": "local", "percentile": 0.94,
             "min_area": 96, "contrast": True, "filter_kind": "bilateral"},
        ],
    }
    configs: Configurations = {}
    groups = {}
    for variant, settings in variants.items():
        for index, params in enumerate(settings):
            name = f"combined_{variant}_{index:02}"
            configs[name] = ("combined", params)
            groups[name] = variant
    return configs, groups


def parameter_grid() -> Configurations:
    """Enumerate fixed settings before accessing the validation or test results."""
    grid: Configurations = {"otsu_baseline": ("otsu", {})}
    for (low, high), blur, darkness in product(
        [(15, 45), (30, 90), (50, 140), (75, 200)], [3, 5, 7], [5, 12, 20],
    ):
        grid[f"canny_{low}_{high}_b{blur}_d{darkness}"] = (
            "canny", {"low": low, "high": high, "blur_size": blur, "min_darkness": darkness},
        )
    for kernel, threshold in product([5, 9, 15, 21], [20, 35, 50, 65, 80, 95]):
        grid[f"morphology_k{kernel}_t{threshold}"] = (
            "morphology", {"kernel_size": kernel, "min_response": threshold},
        )
    return grid


def _select_combined(ranked: pd.DataFrame, configs: Configurations) -> pd.Series:
    """Within 0.005 micro F1 of the leader, favor fewer processing operations."""
    settings = ranked[ranked["method"] == "combined"]
    eligible = settings[settings["micro_f1"] >= settings["micro_f1"].iloc[0] - 0.005]

    def complexity(name: str) -> tuple[bool, bool, bool, bool]:
        params = configs[name][1]
        return (bool(params["min_elongation"]), bool(params["fine_kernel_size"]),
                params["threshold_mode"] == "local", params["contrast"])

    index = min(eligible.index, key=lambda i: complexity(eligible.at[i, "configuration"]))
    return eligible.loc[index]


def run(development: list[Pair], validation: list[Pair], output: Path) -> Configurations:
    """Compare the shortlist on both splits and select only from validation scores."""
    combined, groups = _combined_grid()
    grid = parameter_grid() | combined
    per_image, summary = score_dataset(validation, grid)
    summary["parameters"] = [json.dumps(grid[name][1], sort_keys=True) for name in summary["configuration"]]
    save_metrics(output, per_image, summary)
    ranked = summary.sort_values(["micro_f1", "macro_f1", "configuration"], ascending=[False, False, True])
    winners = ranked.drop_duplicates("method").set_index("method")
    optimized = _select_combined(ranked, grid)
    selected = {}
    report = {}
    for method in ("otsu", "canny", "morphology", "combined"):
        entry = optimized if method == "combined" else winners.loc[method]
        name = entry["configuration"]
        selected[method] = grid[name]
        report[method] = {
            "configuration": name, "parameters": grid[name][1], "validation_micro_f1": float(entry["micro_f1"]),
        }
    output_file(output, "metrics", "selected.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_sensitivity_chart(output_file(output, "charts", "sensitivity.png"), summary, grid, SENSITIVITY_AXES)
    validation_results = ranked[ranked["method"] == "combined"].assign(variant=lambda rows: rows["configuration"].map(groups))
    representative = (
        validation_results.assign(selected=lambda rows: rows["configuration"] == optimized["configuration"])
        .sort_values("selected", ascending=False, kind="stable").drop_duplicates("variant").drop(columns="selected")
    )
    names = representative["configuration"].tolist()
    development_rows, development_summary = score_dataset(development, combined)
    development_rows.to_csv(output_file(output, "metrics", "optimization_development_per_image.csv"), index=False)
    development_summary["parameters"] = development_summary["configuration"].map(summary.set_index("configuration")["parameters"])
    development_summary["variant"] = development_summary["configuration"].map(groups)
    comparison = pd.concat([
        development_summary[development_summary["configuration"].isin(names)].assign(split="development"),
        representative.assign(split="validation"),
    ], ignore_index=True)
    comparison["selected"] = comparison["configuration"] == optimized["configuration"]
    comparison.sort_values(["variant", "split"]).to_csv(output_file(output, "metrics", "optimization_summary.csv"), index=False)
    return selected
