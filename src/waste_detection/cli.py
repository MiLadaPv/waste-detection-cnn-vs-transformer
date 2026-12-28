"""Command-line entry point for the waste-detection experiment pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from waste_detection.config import load_config
from waste_detection.data.prepare import prepare_taco
from waste_detection.evaluate import evaluate_all
from waste_detection.report import generate_report
from waste_detection.train import train_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="waste-detection",
        description="CNN (YOLOv8) vs Transformer (RT-DETR) waste detection pipeline",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/taco.yaml"),
        help="Path to experiment YAML config",
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    p_prep = sub.add_parser("prepare", help="Download TACO and export YOLO dataset")
    p_prep.add_argument("--skip-download", action="store_true", help="Use already downloaded images")

    p_train = sub.add_parser("train", help="Train configured models")
    p_train.add_argument("--models", nargs="+", help="Subset of model names to train")
    p_train.add_argument("--epochs", type=int, help="Override training epochs")
    p_train.add_argument("--device", type=str, help="Override device (e.g. '0' or 'cpu')")
    p_train.add_argument("--force", action="store_true", help="Retrain even if a finished checkpoint exists")

    p_eval = sub.add_parser("evaluate", help="Evaluate trained models and benchmark speed")
    p_eval.add_argument("--models", nargs="+", help="Subset of model names to evaluate")
    p_eval.add_argument("--device", type=str, help="Override device (e.g. '0' or 'cpu')")
    p_eval.add_argument("--skip-qualitative", action="store_true", help="Skip saving prediction images")

    p_bench = sub.add_parser("benchmark", help="Benchmark inference latency, FPS, and GPU memory")
    p_bench.add_argument("--models", nargs="+", help="Subset of model names to benchmark")
    p_bench.add_argument("--devices", nargs="+", help="Devices to benchmark (e.g. cuda cpu)")

    sub.add_parser("report", help="Generate comparison table and trade-off plots")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.stage == "prepare":
        prepare_taco(cfg, skip_download=args.skip_download)
    elif args.stage == "train":
        train_all(
            cfg,
            model_names=args.models,
            epochs=args.epochs,
            device=args.device,
            force=args.force,
        )
    elif args.stage == "evaluate":
        evaluate_all(
            cfg,
            model_names=args.models,
            device=args.device,
            skip_qualitative=args.skip_qualitative,
        )
    elif args.stage == "benchmark":
        device = args.devices[0] if args.devices else None
        evaluate_all(cfg, model_names=args.models, device=device, skip_qualitative=True)
    elif args.stage == "report":
        generate_report(cfg.paths.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
