"""CPU-only command-line application for classical road crack segmentation."""

import argparse
from importlib.metadata import version
from inspect import signature
import json
from pathlib import Path
import sys

import cv2
import pandas as pd

from experiments import suite
from src.dataset import DEFAULT_DATASET, DEFAULT_SEED, PROJECT_ROOT, SPLIT_NAMES, audit_dataset, image_index, load_mask, write_audit
from src.detection import DETECTORS, combined
from src.evaluation import Configurations, run_detector, save_metrics, score_dataset
from src.utils import check_output_directory, output_file, read_image
from src.visualization import save_comparison, save_prediction, save_samples

DEFAULT_OUTPUT = PROJECT_ROOT / "results"


def configurations(method: str, config_file: Path | None) -> Configurations:
    """Read detector keyword arguments or a validation-selected settings file."""
    raw = json.loads(config_file.read_text(encoding="utf-8")) if config_file is not None else {}
    if not isinstance(raw, dict) or raw.keys() - DETECTORS.keys():
        raise ValueError("Config must be a JSON object keyed by detector name")
    parsed = {}
    for name, value in raw.items():
        if not isinstance(value, dict):
            raise ValueError(f"Config for {name} must be a JSON object")
        params = value.get("parameters", value)
        supported = signature(DETECTORS[name]).parameters
        if not isinstance(params, dict) or params.keys() - (supported.keys() - {"image"}):
            raise ValueError(f"Unknown or invalid parameters for {name}")
        for key, setting in params.items():
            expected = type(supported[key].default)
            if type(setting) is not expected and not (expected is float and type(setting) is int):
                raise ValueError(f"{name}.{key} must be {expected.__name__}")
        if name == "combined" and params and combined.OPTIMIZATION_OPTIONS.isdisjoint(params):
            params = combined.LEGACY_PARAMETERS | params
        parsed[name] = params
    names = DETECTORS if method == "all" else [method]
    return {name: (name, parsed.get(name, {})) for name in names}


def _detect(args: argparse.Namespace) -> None:
    if args.image is not None:
        sources = [args.image]
        images = {args.image.stem: args.image}
        if args.ground_truth is not None:
            sources.append(args.ground_truth)
    else:
        if args.ground_truth is not None:
            raise ValueError("--ground-truth is only valid with --image")
        sources = [args.folder]
        folder = next((args.folder / name for name in ("image", "raw") if (args.folder / name).is_dir()), args.folder)
        images = image_index(folder)
        sources.extend(images.values())
    if not images:
        raise ValueError("No supported photographs found")
    output = check_output_directory(args.output, *sources)
    if args.config is not None:
        for name in ("masks", "overlays", "edges", "comparisons"):
            check_output_directory(output / name, args.config)
    configs = configurations(args.method, args.config)
    truth = load_mask(args.ground_truth) if args.ground_truth is not None else None
    for index, (image_id, path) in enumerate(images.items()):
        image = read_image(path)
        if truth is not None and truth.shape != image.shape[:2]:
            raise ValueError(f"Shape mismatch: image {image.shape[:2]}, annotation {truth.shape}")
        predictions = {}
        for name, (method, params) in configs.items():
            mask, edges = run_detector(method, image, params)
            save_prediction(output, image_id, name, image, mask, edges)
            predictions[name] = mask
        if index == 0 and (len(predictions) > 1 or truth is not None):
            save_comparison(output_file(output, "comparisons", f"{image_id}.png"), image, predictions, truth)
    print(f"Processed {len(images)} photograph(s) with {len(configs)} method(s). Outputs: {output}")


def _print_scores(title: str, summary: pd.DataFrame) -> None:
    print(title)
    columns = ["configuration", "images", "micro_precision", "micro_recall", "micro_f1", "micro_iou", "mean_ms"]
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def _dataset_command(args: argparse.Namespace) -> None:
    output = check_output_directory(args.output, args.dataset)
    if args.command == "evaluate":
        if args.config is not None:
            check_output_directory(output / "dataset", args.config)
            check_output_directory(output / "evaluation" / args.split, args.config)
        configs = configurations(args.method, args.config)
    dataset = audit_dataset(args.dataset)
    splits = write_audit(dataset, output, args.seed)
    print(f"Audited {len(dataset.pairs)} usable pairs. " + ", ".join(f"{key} {len(ids)}" for key, ids in splits.items()))
    for issue in dataset.issues:
        if issue.severity != "info":
            print(f"{issue.severity}: {issue.id} {issue.detail}")
    if args.command == "dataset":
        samples = [(key, *dataset.pairs[key].load()) for key in sorted(splits["development"])[:args.samples]]
        save_samples(output_file(output, "dataset", "samples.png"), samples)
    elif args.command == "evaluate":
        keys = sorted(dataset.pairs) if args.split == "all" else splits[args.split]
        destination = output_file(output, "evaluation", args.split)
        per_image, summary = score_dataset([dataset.pairs[key] for key in keys], configs, artifacts=destination)
        save_metrics(destination, per_image, summary)
        settings = {method: params for method, (_, params) in configs.items()}
        output_file(destination, "metrics", "settings.json").write_text(
            json.dumps({"split": args.split, "seed": args.seed, "parameters": settings}, indent=2) + "\n",
            encoding="utf-8",
        )
        _print_scores(f"Evaluation ({args.split})", summary)
    else:
        destination = output_file(output, "experiments")
        for title, summary in suite.run(dataset, splits, destination, args.study).items():
            _print_scores(title, summary)
        versions = {name: version(name) for name in ("numpy", "scipy", "matplotlib", "pandas")}
        run_info = {"seed": args.seed, "study": args.study, "python": sys.version.split()[0], "opencv": cv2.__version__, **versions}
        output_file(destination, "environment.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(f"Outputs: {output}")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _parser(experiment_prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    detect = sub.add_parser("detect", help="segment an original photograph or batch of photographs")
    source = detect.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--folder", type=Path, help="photo directory or dataset root")
    detect.add_argument("--ground-truth", type=Path, help="optional paired annotation for a single image figure")
    dataset = sub.add_parser("dataset", help="audit the source, save splits, and visualize examples")
    dataset.add_argument("--samples", type=_positive_int, default=3)
    evaluate = sub.add_parser("evaluate", help="score detectors against pixel annotations")
    evaluate.add_argument("--split", choices=(*SPLIT_NAMES, "all"), default="test")
    experiments = sub.add_parser(
        "experiments", prog=experiment_prog, help="run comparison, ablation, sensitivity, and failure analysis",
    )
    experiments.add_argument("--study", choices=("all", "comparison", "ablation", "parameters", "failures"), default="all")
    for command in (detect, dataset, evaluate, experiments):
        command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="separate directory for generated files")
    for command in (detect, evaluate):
        command.add_argument("--method", choices=("all", *DETECTORS), default="all")
        command.add_argument("--config", type=Path, help="JSON settings keyed by method, or generated selected.json")
    for command in (dataset, evaluate, experiments):
        command.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="dataset root directory")
        command.add_argument("--seed", type=int, default=DEFAULT_SEED, help="split seed (default: 42)")
    return parser


def main(argv: list[str] | None = None, *, experiment_prog: str | None = None) -> int:
    """Validate arguments and execute a command with stable CPU settings."""
    parser = _parser(experiment_prog)
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    try:
        if args.command == "detect":
            _detect(args)
        else:
            _dataset_command(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, NotImplementedError, cv2.error) as exc:
        parser.exit(2, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
