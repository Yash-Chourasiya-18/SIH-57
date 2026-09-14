"""MarineEye AI4Shipwrecks — Evaluation Diagnostic & Error Analysis Script

Analyzes model predictions across the held-out test set:
- Computes True Positives, False Positives, False Negatives
- Identifies specific false-positive swaths (backgrounds with spurious detections)
- Identifies specific false-negative swaths (un-detected shipwreck targets)
- Saves rendered diagnostic visualizations into project/evaluations/diagnostics/

Usage:
    python project/training/analyze_eval_diagnostics.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_YOLO = PROJECT_ROOT.parent / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
BEST_WEIGHTS = SCRIPT_DIR / "runs" / "marineeye_ship_debris_baseline" / "weights" / "best.pt"
OUTPUT_DIAG_DIR = PROJECT_ROOT / "evaluations" / "diagnostics"


def analyze_split(
    weights_path: Path = BEST_WEIGHTS,
    yolo_dir: Path = DATASET_YOLO,
    split: str = "test",
    output_dir: Path = OUTPUT_DIAG_DIR,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = yolo_dir / "images" / split
    lbl_dir = yolo_dir / "labels" / split

    model = YOLO(str(weights_path))

    images = sorted(list(img_dir.glob("*.png")))
    print(f"Analyzing {len(images)} images in '{split}' split at conf={conf_thresh}...")

    tp_list = []
    fp_list = []
    fn_list = []
    tn_list = []

    for img_path in images:
        fname = img_path.name
        lbl_path = lbl_dir / f"{img_path.stem}.txt"

        # Load ground truth boxes (pixel coords)
        with Image.open(img_path) as im:
            im_w, im_h = im.size

        gt_boxes = []
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        xc, yc, bw, bh = map(float, parts[1:])
                        x1 = (xc - bw / 2.0) * im_w
                        y1 = (yc - bh / 2.0) * im_h
                        x2 = (xc + bw / 2.0) * im_w
                        y2 = (yc + bh / 2.0) * im_h
                        gt_boxes.append([x1, y1, x2, y2])

        # Run inference
        results = model.predict(
            source=str(img_path),
            conf=conf_thresh,
            iou=iou_thresh,
            imgsz=1024,
            device=0,
            verbose=False,
        )[0]

        pred_boxes = []
        pred_confs = []
        if results.boxes is not None and len(results.boxes) > 0:
            for b in results.boxes:
                coords = b.xyxy[0].cpu().numpy().tolist()
                c = float(b.conf[0].cpu().item())
                pred_boxes.append(coords)
                pred_confs.append(c)

        # Match preds and GT
        matched_gt = set()
        matched_pred = set()

        for p_idx, pb in enumerate(pred_boxes):
            best_iou = 0.0
            best_gt = -1
            for g_idx, gb in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue
                # Calculate IoU
                ix1 = max(pb[0], gb[0])
                iy1 = max(pb[1], gb[1])
                ix2 = min(pb[2], gb[2])
                iy2 = min(pb[3], gb[3])
                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter = iw * ih
                a_pred = (pb[2] - pb[0]) * (pb[3] - pb[1])
                a_gt = (gb[2] - gb[0]) * (gb[3] - gb[1])
                union = a_pred + a_gt - inter
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g_idx

            if best_iou >= 0.25 and best_gt >= 0:
                matched_gt.add(best_gt)
                matched_pred.add(p_idx)
                tp_list.append({
                    "image": fname,
                    "pred_box": pb,
                    "gt_box": gt_boxes[best_gt],
                    "iou": best_iou,
                    "conf": pred_confs[p_idx],
                })
            else:
                fp_list.append({
                    "image": fname,
                    "pred_box": pb,
                    "conf": pred_confs[p_idx],
                    "is_negative_background": len(gt_boxes) == 0,
                })

        for g_idx, gb in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                fn_list.append({
                    "image": fname,
                    "gt_box": gb,
                })

        if len(gt_boxes) == 0 and len(pred_boxes) == 0:
            tn_list.append(fname)

    summary = {
        "split": split,
        "total_images": len(images),
        "true_positives": len(tp_list),
        "false_positives": len(fp_list),
        "false_negatives": len(fn_list),
        "true_negatives": len(tn_list),
        "fp_examples": fp_list[:10],
        "fn_examples": fn_list[:10],
    }

    # Render top FP and FN examples
    for i, fp in enumerate(fp_list[:5]):
        render_diagnostic_card(
            img_path=img_dir / fp["image"],
            pred_boxes=[fp["pred_box"]],
            gt_boxes=[],
            title=f"FALSE POSITIVE (conf={fp['conf']:.2f})",
            out_path=output_dir / f"fp_{split}_{i+1}_{Path(fp['image']).stem}.jpg",
            is_fp=True,
        )

    for i, fn in enumerate(fn_list[:5]):
        render_diagnostic_card(
            img_path=img_dir / fn["image"],
            pred_boxes=[],
            gt_boxes=[fn["gt_box"]],
            title="FALSE NEGATIVE (MISSED TARGET)",
            out_path=output_dir / f"fn_{split}_{i+1}_{Path(fn['image']).stem}.jpg",
            is_fp=False,
        )

    out_json = output_dir / f"diagnostics_{split}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Diagnostic analysis for '{split}': TP={len(tp_list)}, FP={len(fp_list)}, FN={len(fn_list)}, TN={len(tn_list)}")
    print(f"Diagnostics report written to: {out_json}")
    return summary


def render_diagnostic_card(
    img_path: Path,
    pred_boxes: List[List[float]],
    gt_boxes: List[List[float]],
    title: str,
    out_path: Path,
    is_fp: bool = False,
) -> None:
    with Image.open(img_path) as im:
        img_rgb = im.convert("RGB")
        w, h = im.size

    # Focus crop around the target box
    box = (pred_boxes + gt_boxes)[0] if (pred_boxes + gt_boxes) else [0, 0, min(w, 800), min(h, 800)]
    pad = 140
    c1 = max(0, int(box[0] - pad))
    r1 = max(0, int(box[1] - pad))
    c2 = min(w, int(box[2] + pad))
    r2 = min(h, int(box[3] + pad))

    crop = img_rgb.crop((c1, r1, c2, r2))
    draw = ImageDraw.Draw(crop)

    # Draw GT in cyan
    for gb in gt_boxes:
        draw.rectangle([gb[0] - c1, gb[1] - r1, gb[2] - c1, gb[3] - r1], outline="#06b6d4", width=3)
        draw.rectangle([gb[0] - c1, gb[1] - r1 - 18, gb[0] - c1 + 120, gb[1] - r1], fill="black")
        draw.text((gb[0] - c1 + 4, gb[1] - r1 - 16), "Ground Truth", fill="#06b6d4")

    # Draw Pred in red/magenta
    for pb in pred_boxes:
        draw.rectangle([pb[0] - c1, pb[1] - r1, pb[2] - c1, pb[3] - r1], outline="#f43f5e", width=3)
        draw.rectangle([pb[0] - c1, pb[1] - r1 - 18, pb[0] - c1 + 140, pb[1] - r1], fill="black")
        draw.text((pb[0] - c1 + 4, pb[1] - r1 - 16), "Model Prediction", fill="#f43f5e")

    # Banner
    crop_w, crop_h = crop.size
    badge_bg = "#dc2626" if is_fp else "#eab308"
    draw.rectangle([0, 0, crop_w, 24], fill=badge_bg)
    draw.text((8, 4), f"{title} | {img_path.name}", fill="black")

    crop.save(out_path, format="JPEG", quality=90)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze model predictions across a split")
    parser.add_argument("--weights", type=Path, default=BEST_WEIGHTS, help="Path to weights .pt")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"], help="Dataset split")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIAG_DIR, help="Output directory")
    args = parser.parse_args()

    analyze_split(
        weights_path=args.weights,
        split=args.split,
        conf_thresh=args.conf,
        output_dir=args.output_dir,
    )
