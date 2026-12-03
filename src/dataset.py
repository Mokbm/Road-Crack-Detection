"""Load and audit CrackForest or a folder of paired photographs and masks."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from random import Random
from zlib import error as ZlibError

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from src.utils import IMAGE_EXTENSIONS, output_file, read_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CFD_CANDIDATES = (
    PROJECT_ROOT / "CrackForest-dataset-master" / "CrackForest-dataset-master",
    PROJECT_ROOT / "CrackForest-dataset-master",
    PROJECT_ROOT / "CrackForest-dataset",
)
CFD_DIR = next((path for path in CFD_CANDIDATES if (path / "image").is_dir()), CFD_CANDIDATES[0])
DEFAULT_DATASET = CFD_DIR if CFD_DIR.is_dir() else PROJECT_ROOT / "data"
SPLIT_NAMES = ("development", "validation", "test")
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Pair:
    """A photograph and its selected annotation."""

    id: str
    image: Path
    mask: Path

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        image = read_image(self.image)
        mask = load_mask(self.mask)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Shape mismatch: image {image.shape[:2]}, annotation {mask.shape}")
        return image, mask


@dataclass(frozen=True)
class Issue:
    """An audit finding associated with a dataset ID."""

    severity: str
    id: str
    detail: str


@dataclass
class Dataset:
    """Validated pairs, source fingerprints, and findings from the audit."""

    pairs: dict[str, Pair]
    records: list[dict]
    issues: list[Issue]

    def require_valid(self) -> None:
        errors = [f"{issue.id}: {issue.detail}" for issue in self.issues if issue.severity == "error"]
        if errors:
            raise ValueError("Dataset audit failed:\n" + "\n".join(errors))
        if not self.pairs:
            raise ValueError("No usable image/mask pairs found")


def image_index(directory: Path) -> dict[str, Path]:
    """Index original photographs by stem without reading annotations."""
    return _index(directory, IMAGE_EXTENSIONS)


def _index(directory: Path, extensions: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"Directory does not exist: {directory}")
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            key = path.stem.casefold()
            if key in files:
                raise ValueError(f"Ambiguous ID {key!r}: {files[key]} and {path}")
            files[key] = path
    return files


def _seg_labels(path: Path) -> np.ndarray:
    header_text, marker, data = path.read_text(encoding="utf-8").partition("\ndata\n")
    header = dict(line.split(maxsplit=1) for line in header_text.splitlines())
    if not marker or header.get("format") != "ascii cr":
        raise ValueError(f"Unsupported SEG format: {path}")
    width, height, count = (int(header[key]) for key in ("width", "height", "segments"))
    if min(width, height, count) < 1:
        raise ValueError(f"Invalid SEG header: {path}")
    labels = np.full((height, width), -1, dtype=np.int32)
    for line in data.splitlines():
        if not line.strip():
            continue
        label, row, start, end = map(int, line.split())
        if not (0 <= label < count and 0 <= row < height and 0 <= start <= end < width):
            raise ValueError(f"Out-of-bounds SEG run: {path}")
        if np.any(labels[row, start:end + 1] != -1):
            raise ValueError(f"Overlapping SEG runs: {path}")
        labels[row, start:end + 1] = label
    if np.any(labels == -1):
        raise ValueError(f"Incomplete SEG annotation: {path}")
    return labels


def _mat_labels(path: Path) -> np.ndarray:
    try:
        contents = loadmat(path, squeeze_me=False, struct_as_record=False, variable_names=["groundTruth"])
        labels = contents["groundTruth"].item().Segmentation
    except (MatReadError, ValueError, KeyError, AttributeError, IndexError, TypeError, NotImplementedError, ZlibError) as exc:
        raise ValueError(f"Cannot read CFD segmentation: {path} ({exc})") from exc
    if not isinstance(labels, np.ndarray) or labels.ndim != 2 or not np.isin(labels, [1, 2, 3, 4]).all():
        raise ValueError(f"Unexpected CFD segmentation labels: {path}")
    return labels


def load_mask(path: Path) -> np.ndarray:
    """Decode crack regions as uint8, with 255 for crack and 0 for background."""
    suffix = path.suffix.lower()
    if suffix == ".mat":
        # CFD label 3 is enclosed pavement. Labels 2 and 4 mark cracks.
        positive = np.isin(_mat_labels(path), [2, 4])
    elif suffix == ".seg":
        positive = np.isin(_seg_labels(path), [1, 3])
    else:
        labels = read_image(path, cv2.IMREAD_UNCHANGED)
        if labels.ndim != 2 or not np.isin(labels, [0, 1, 255]).all():
            raise ValueError(f"Raster mask must be single-channel with labels 0, 1 or 255: {path}")
        positive = labels != 0
    return positive.astype(np.uint8) * 255


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_dataset(root: Path) -> Dataset:
    """Verify pairing, decodability, dimensions, and agreement of CFD annotation formats."""
    cfd = (root / "image").is_dir()
    alternate_dir = root / "seg"
    if cfd:
        images = image_index(root / "image")
        annotations = _index(root / "groundTruth", {".mat"}) if (root / "groundTruth").is_dir() else {}
        alternate = _index(alternate_dir, {".seg"}) if alternate_dir.is_dir() else {}
        reference = {f"{i:03d}" for i in range(1, 119)}
    else:
        images = image_index(root / "raw")
        annotations = _index(root / "ground_truth", IMAGE_EXTENSIONS - {".jpg", ".jpeg"} | {".mat", ".seg"})
        alternate = {}
        reference = set(images) | set(annotations)

    pairs, records, issues = {}, [], []
    for key in sorted(reference | images.keys() | annotations.keys() | alternate.keys()):
        image = images.get(key)
        primary = annotations.get(key)
        secondary = alternate.get(key)
        mask = primary or secondary
        if image is None or mask is None:
            severity = "error" if key in reference or mask is not None else "info"
            missing = "photograph" if image is None else "annotation"
            if image is None and mask is None:
                missing = "photograph and annotation"
            issues.append(Issue(severity, key, f"Missing {missing}"))
            if image is not None:
                try:
                    read_image(image)
                except (OSError, ValueError) as exc:
                    issues.append(Issue("error", key, str(exc)))
            continue
        pair = Pair(key, image, mask)
        try:
            photo, truth = pair.load()
            if primary is not None and secondary is not None:
                if not np.array_equal(_mat_labels(primary), _seg_labels(secondary) + 1):
                    raise ValueError("MAT and SEG label maps disagree")
            excluded = cfd and key == "042"
            records.append({
                "id": key, "image": image.relative_to(root).as_posix(),
                "mask": mask.relative_to(root).as_posix(), "width": photo.shape[1],
                "height": photo.shape[0], "crack_pixels": int(np.count_nonzero(truth)),
                "image_sha256": _sha256(image), "mask_sha256": _sha256(mask),
                "status": "excluded" if excluded else "included",
            })
            if excluded:
                issues.append(Issue("warning", key, "Published photograph/annotation mismatch; excluded"))
            else:
                pairs[key] = pair
        except (OSError, ValueError, KeyError, TypeError, IndexError, NotImplementedError) as exc:
            issues.append(Issue("error", key, str(exc)))
    return Dataset(pairs, records, issues)


def make_splits(ids: list[str], seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    """Shuffle sorted IDs with a fixed seed and create approximately 60/20/20 splits."""
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError("Splits require at least three distinct image IDs")
    shuffled = sorted(ids)
    Random(seed).shuffle(shuffled)
    held_out = max(1, round(len(ids) * 0.2))
    return dict(zip(SPLIT_NAMES, (shuffled[2 * held_out:], shuffled[:held_out], shuffled[held_out:2 * held_out])))


def write_audit(dataset: Dataset, output: Path, seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    """Save source fingerprints, audit findings, and the reproducible split manifest."""
    report = {"pairs": dataset.records, "issues": [asdict(issue) for issue in dataset.issues]}
    output_file(output, "dataset", "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    dataset.require_valid()
    splits = make_splits(list(dataset.pairs), seed)
    output_file(output, "dataset", "splits.json").write_text(
        json.dumps({"seed": seed, **splits}, indent=2) + "\n", encoding="utf-8"
    )
    return splits
