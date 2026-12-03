import json

import cv2
import numpy as np
import pytest
from scipy.io import savemat

from src.dataset import CFD_DIR, audit_dataset, load_mask, make_splits, write_audit


def test_pairs_and_manifest(paired_folders):
    dataset = audit_dataset(paired_folders)
    dataset.require_valid()
    assert set(dataset.pairs) == {"échantillon", "002", "003"}
    image, mask = dataset.pairs["échantillon"].load()
    assert image.shape == (8, 12, 3)
    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask) == 8
    output = paired_folders / "generated"
    splits = write_audit(dataset, output)
    assert json.loads((output / "dataset" / "splits.json").read_text(encoding="utf-8")) == {"seed": 42, **splits}


def test_missing_corrupt_and_mismatched_sources(paired_folders):
    raw, masks = paired_folders / "raw", paired_folders / "ground_truth"
    (masks / "002.png").unlink()
    (raw / "003.png").write_bytes(b"bad PNG bytes")
    (masks / "échantillon.png").write_bytes(cv2.imencode(".png", np.zeros((3, 3), dtype=np.uint8))[1].tobytes())
    (masks / "004.png").write_bytes(b"orphan mask")
    (raw / "005.png").write_bytes((raw / "échantillon.png").read_bytes())
    (masks / "005.mat").write_bytes(b"bad MAT bytes")
    dataset = audit_dataset(paired_folders)
    errors = {issue.id: issue.detail for issue in dataset.issues}
    assert "Missing annotation" in errors["002"]
    assert "Cannot decode image" in errors["003"]
    assert "Missing photograph" in errors["004"]
    assert "Cannot read CFD segmentation" in errors["005"]
    assert "Shape mismatch" in errors["échantillon"]
    with pytest.raises(ValueError, match="Dataset audit failed"):
        dataset.require_valid()


def test_cfd_label_mapping(tmp_path):
    mat = tmp_path / "annotation.mat"
    seg = tmp_path / "annotation.seg"
    savemat(mat, {"groundTruth": {"Segmentation": np.array([[1, 2, 3, 4]], dtype=np.uint8)}})
    seg.write_text(
        "width 4\nheight 1\nsegments 4\nformat ascii cr\ndata\n0 0 0 0\n1 0 1 1\n2 0 2 2\n3 0 3 3\n",
        encoding="utf-8",
    )
    expected = np.array([[0, 255, 0, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(load_mask(mat), expected)
    np.testing.assert_array_equal(load_mask(seg), expected)


def test_splits_are_disjoint_exhaustive_and_deterministic():
    ids = [f"{number:03d}" for number in range(117)]
    splits = make_splits(ids)
    assert splits == make_splits(ids[::-1])
    assert splits != make_splits(ids, seed=43)
    assert list(map(len, splits.values())) == [71, 23, 23]
    assert sorted(key for subset in splits.values() for key in subset) == ids


def test_real_cfd_audit(real_photo_path):
    dataset = audit_dataset(CFD_DIR)
    dataset.require_valid()
    assert len(dataset.pairs) == 117
    assert {record["id"] for record in dataset.records if record["status"] == "excluded"} == {"042"}
    assert sum(issue.severity == "info" for issue in dataset.issues) == 37
    assert {(record["width"], record["height"]) for record in dataset.records} == {(480, 320)}
    path = dataset.pairs["001"].mask
    np.testing.assert_array_equal(load_mask(path), load_mask(CFD_DIR / "seg" / "001.seg"))
