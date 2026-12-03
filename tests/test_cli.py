import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from main import configurations
from src.dataset import PROJECT_ROOT
from src.utils import read_image


def _cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), *map(str, args)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def test_detect_cli_preserves_original_bytes(real_photo_path, tmp_path):
    before = real_photo_path.read_bytes()
    response = _cli("detect", "--image", real_photo_path, "--method", "all", "--output", tmp_path)
    assert response.returncode == 0, response.stderr
    assert real_photo_path.read_bytes() == before
    assert len(list((tmp_path / "masks").glob("*/*.png"))) == 4
    assert len(list((tmp_path / "overlays").glob("*/*.png"))) == 4
    raw_edges = read_image(tmp_path / "edges" / "canny" / "001.png")
    canny_region = read_image(tmp_path / "masks" / "canny" / "001.png")
    assert raw_edges.shape == canny_region.shape == (320, 480, 3)
    assert not np.array_equal(raw_edges, canny_region)
    assert (tmp_path / "comparisons" / "001.png").is_file()


def test_folder_cli_and_output_guard(paired_folders):
    root = paired_folders
    photo = root / "raw" / "002.png"
    before = photo.read_bytes()
    rejected = _cli("detect", "--folder", root, "--output", root / "raw")
    assert rejected.returncode == 2
    assert "Output must be separate from source" in rejected.stderr
    output = root.with_name(root.name + "-generated")
    result = _cli("detect", "--folder", root, "--method", "otsu", "--output", output)
    assert result.returncode == 0, result.stderr
    assert len(list((output / "masks" / "otsu").glob("*.png"))) == 3
    assert photo.read_bytes() == before


def test_evaluation_cli_config_inside_output(paired_folders):
    output = paired_folders.with_name(paired_folders.name + "-generated")
    config = output / "experiments" / "selected.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"morphology": {"parameters": {"kernel_size": 9}}}), encoding="utf-8")
    result = _cli("evaluate", "--dataset", paired_folders, "--output", output, "--config", config, "--split", "all")
    assert result.returncode == 0, result.stderr
    metrics = output / "evaluation" / "all" / "metrics"
    per_image = pd.read_csv(metrics / "per_image.csv")
    assert (per_image.groupby("image_id").size() == 4).all()
    assert len(per_image) == 12
    assert (per_image[["tp", "tn", "fp", "fn"]].sum(axis=1) == 96).all()
    assert json.loads((metrics / "settings.json").read_text(encoding="utf-8"))["parameters"]["morphology"] == {"kernel_size": 9}


def test_legacy_combined_config_retains_fixed_threshold(tmp_path):
    config = tmp_path / "selected.json"
    params = {"kernel_size": 5, "min_response": 100, "filter_size": 3}
    config.write_text(json.dumps({"combined": {"parameters": params}}), encoding="utf-8")
    _, settings = configurations("combined", config)["combined"]
    assert settings["threshold_mode"] == "fixed"
    assert settings["fine_kernel_size"] == 0
    assert settings["filter_kind"] == "bilateral"
    assert settings["contrast"] is True
    assert all(settings[key] == value for key, value in params.items())
