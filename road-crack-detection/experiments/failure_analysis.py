"""Experiment D: rank actual pixel errors and export visual evidence."""

import json
from pathlib import Path

import cv2
import pandas as pd

from src.dataset import Pair
from src.evaluation import Configurations
from src.utils import output_file, read_image
from src.visualization import save_failure

REVIEW_FILE = Path(__file__).with_name("reviewed_cases.json")


def run(
    test: list[Pair], metrics: pd.DataFrame, selected: Configurations, source_hashes: dict[str, tuple[str, str]],
    comparison_dir: Path, output: Path,
) -> None:
    """Export ranked FP/FN cases and manually reviewed observations for matching files."""
    pairs = {pair.id: pair for pair in test}
    ranked = metrics.copy()
    ranked["false_positive_rate"] = ranked["fp"].div((ranked["fp"] + ranked["tn"]).clip(lower=1))
    ranked["miss_rate"] = ranked["fn"].div((ranked["tp"] + ranked["fn"]).clip(lower=1))
    ranked.sort_values(["configuration", "f1", "image_id"]).to_csv(output_file(output, "ranking.csv"), index=False)
    examples = []
    rendered = set()

    def export(row: pd.Series, category: str, observation: str) -> None:
        method, image_id = row["configuration"], row["image_id"]
        figure = f"{method}__{image_id}.png"
        if figure not in rendered:
            image, truth = pairs[image_id].load()
            mask = read_image(comparison_dir / "masks" / method / f"{image_id}.png", cv2.IMREAD_GRAYSCALE)
            title = f"{method} | {image_id} | F1 {row['f1']:.3f}"
            save_failure(output_file(output, "examples", figure), image, truth, mask, title)
            rendered.add(figure)
        examples.append({
            "category": category, "method": method, "image_id": image_id, "f1": row["f1"],
            "fp": row["fp"], "fn": row["fn"], "observation": observation, "figure": f"examples/{figure}",
        })

    for method, rows in ranked.groupby("configuration", sort=False):
        for category, column, ascending in (
            ("lowest_f1", "f1", True), ("false_positives", "fp", False), ("missed_cracks", "fn", False),
        ):
            errors = rows[(rows["fp"] + rows["fn"]) > 0] if ascending else rows[rows[column] > 0]
            if not errors.empty:
                row = errors.sort_values([column, "image_id"], ascending=[ascending, True]).iloc[0]
                export(row, category, f"Ranked by {column} for {method}")

    reviewed = json.loads(REVIEW_FILE.read_text(encoding="utf-8"))
    for case in reviewed:
        image_id, method = case["image_id"], case["method"]
        if image_id not in pairs or source_hashes.get(image_id) != (case["image_sha256"], case["mask_sha256"]):
            continue
        if method not in selected or selected[method][1] != case["parameters"]:
            continue
        row = ranked.loc[(ranked["image_id"] == image_id) & (ranked["configuration"] == method)].iloc[0]
        if all(row[key] == count for key, count in case["expected_errors"].items()):
            export(row, case["category"], case["observation"])
    fields = ("category", "method", "image_id", "f1", "fp", "fn", "observation", "figure")
    pd.DataFrame(examples, columns=fields).to_csv(output_file(output, "examples.csv"), index=False)
