import cv2
import numpy as np
import pytest

from src.dataset import CFD_DIR


@pytest.fixture(scope="session")
def real_photo_path():
    path = CFD_DIR / "image" / "001.jpg"
    if not path.is_file():
        pytest.skip("Local CrackForest photographs are unavailable")
    return path


@pytest.fixture
def paired_folders(tmp_path):
    raw, truth = tmp_path / "raw", tmp_path / "ground_truth"
    raw.mkdir()
    truth.mkdir()
    mask = np.zeros((8, 12), dtype=np.uint8)
    mask[:, 3] = 255
    image = np.full((8, 12, 3), 190, dtype=np.uint8)
    image[:, 3] = 70
    for name in ("échantillon", "002", "003"):
        (raw / f"{name}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
        (truth / f"{name}.png").write_bytes(cv2.imencode(".png", mask)[1].tobytes())
    return tmp_path
