"""MarineEye AI4Shipwrecks YOLO Evaluation Script

Evaluates a trained YOLO model against the held-out test split (images/test, labels/test).
Computes test metrics:
- Precision, Recall, mAP@50, mAP@50-95
- Confusion matrix
- Per-image prediction visualizations with ground truth comparisons

DO NOT run until a model is genuinely trained on the complete reviewed dataset.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("marineeye.evaluate")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "marineeye_yolo.yaml"


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate(
    model_path: Path,
    config_path: Path = DEFAULT_CONFIG,
    split: str = "test",
    save_json: bool = True,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """Evaluates a trained YOLO model on a dataset split."""
    if not model_path.exists():
        logger.error(f"Trained model checkpoint not found: {model_path}")
        logger.error("Model training has not occurred yet. Review must be completed before training.")
        sys.exit(1)

    cfg = load_config(config_path)
    dataset_path_str = cfg.get("dataset", {}).get("path") if isinstance(cfg.get("dataset"), dict) else cfg.get("data")
    if not dataset_path_str:
        dataset_path_str = "dataset/raw/AI4Shipwrecks/yolo/data.yaml"
    data_yaml = PROJECT_ROOT.parent / dataset_path_str.replace("\\", "/")
    if not data_yaml.exists():
        logger.error(f"Dataset YAML not found at: {data_yaml}")
        sys.exit(1)

    # Check test dataset exists
    with open(data_yaml, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    test_rel = data_cfg.get("test")
    dataset_root = data_yaml.parent
    test_dir = dataset_root / test_rel if test_rel else None

    if not test_dir or not test_dir.exists():
        logger.error(f"Test split directory does not exist: {test_dir}")
        sys.exit(1)

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        logger.error("ultralytics package is required for evaluation. Run: pip install ultralytics")
        sys.exit(1)

    eval_cfg = cfg.get("evaluation", {})
    output_dir = PROJECT_ROOT / eval_cfg.get("output_dir", "evaluations")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("==================================================")
    logger.info(f"  MarineEye YOLO Model {split.upper()} Evaluation")
    logger.info("==================================================")
    logger.info(f"Model:        {model_path}")
    logger.info(f"Dataset YAML: {data_yaml}")
    logger.info(f"Split:        {split}")
    logger.info(f"Output Dir:   {output_dir}")
    logger.info("--------------------------------------------------")

    model = YOLO(str(model_path))

    dev = cfg.get("training", {}).get("device", 0) if "training" in cfg else cfg.get("device", 0)
    if str(dev).lower() == "auto" or dev is None:
        import torch
        dev = 0 if torch.cuda.is_available() else "cpu"

    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=cfg.get("training", {}).get("imgsz", 1024) if "training" in cfg else cfg.get("imgsz", 1024),
        batch=cfg.get("training", {}).get("batch_size", 8) if "training" in cfg else cfg.get("batch_size", 8),
        device=dev,
        workers=cfg.get("training", {}).get("workers", 4) if "training" in cfg else cfg.get("workers", 4),
        conf=eval_cfg.get("conf_threshold", 0.25),
        iou=eval_cfg.get("iou_threshold", 0.5),
        project=str(output_dir),
        name=f"{split}_results",
        plots=save_plots,
        save_json=save_json,
    )

    results_summary = {
        "model": str(model_path),
        "split": split,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }

    logger.info("==================================================")
    logger.info("  Test Evaluation Summary")
    logger.info("==================================================")
    logger.info(f"  Precision:   {results_summary['precision']:.4f}")
    logger.info(f"  Recall:      {results_summary['recall']:.4f}")
    logger.info(f"  mAP@50:      {results_summary['map50']:.4f}")
    logger.info(f"  mAP@50-95:   {results_summary['map50_95']:.4f}")
    logger.info("==================================================")

    summary_file = output_dir / "test_results" / "test_metrics_summary.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    logger.info(f"Summary metrics saved to: {summary_file}")

    return results_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MarineEye YOLO model on a split (test/val/train)")
    default_ckpt = PROJECT_ROOT / "training" / "runs" / "marineeye_ship_debris_baseline" / "weights" / "best.pt"
    if not default_ckpt.exists():
        default_ckpt = PROJECT_ROOT / "backend" / "models" / "marineeye_yolo.pt"

    parser.add_argument(
        "--model",
        type=Path,
        default=default_ckpt,
        help="Path to trained YOLO .pt model checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "train"],
        help="Dataset split to evaluate on (test, val, or train)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable evaluation plots generation",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Disable saving COCO-format evaluation json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        model_path=args.model,
        config_path=args.config,
        split=args.split,
        save_json=not args.no_json,
        save_plots=not args.no_plots,
    )
