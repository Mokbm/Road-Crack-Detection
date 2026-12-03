"""Read source pixels and write generated files using Windows-safe paths."""

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) -> np.ndarray:
    """Decode the stored pixel layout, including paths with Unicode characters."""
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded, flags) if encoded.size else None
    except cv2.error as exc:
        raise ValueError(f"Cannot decode image: {path}") from exc
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def check_output_directory(output: Path, *sources: Path) -> Path:
    """Require an output tree disjoint from source files and directories."""
    output = output.resolve()
    for source in sources:
        source = source.resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f"Output must be separate from source: {source}")
    return output


def output_file(root: Path, *parts: str) -> Path:
    """Prepare a generated file path without following links outside the output tree."""
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Generated path escapes the output directory: {path}")
    if path.is_file() and path.stat().st_nlink > 1:
        raise ValueError(f"Generated path is a hard-linked file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_png(path: Path, image: np.ndarray) -> None:
    """Write a lossless generated image."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode PNG: {path}")
    path.write_bytes(encoded.tobytes())
