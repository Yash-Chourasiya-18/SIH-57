"""MarineEye AI4Shipwrecks — Validation Analysis & Threshold Sweep Tool

Evaluates a model strictly on the VALIDATION split:
- Sweeps confidence thresholds
- Evaluates TP, FP (on positive vs negative background swaths), FN, Precision, Recall
- Optionally tests geometric aspect-ratio filtering
- ZERO touch on the held-out test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"


def run_val_analysis(
    weights_path: Path,
    split: str = "val",
    conf_thresholds: List[float] = None,
    iou_thresh: float = 0.45,
    min_aspect_ratio: float = 0.0,
    max_aspect_ratio: float = 999.0,
    min_area_norm: float = 0.0,
    max_area_norm: float = 1.0,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    if conf_thresholds is None:
        conf_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]

    img_dir = DATASET_YOLO / "images" / split
    lbl_dir = DATASET_YOLO / "labels" / split

    images = sorted(list(img_dir.glob("*.png")))
    model = YOLO(str(weights_path))

    # Pre-load ground truth
    ground_truths = {}
    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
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
                        gt_boxes.append({
                            "bbox": [x1, y1, x2, y2],
                            "norm": [xc, yc, bw, bh],
                        })
        ground_truths[img_path.name] = {
            "im_size": (im_w, im_h),
            "gt_boxes": gt_boxes,
            "is_background": len(gt_boxes) == 0,
        }

    # Run predictions once at lowest threshold (0.01) to cache predictions
    raw_preds = {}
    for img_path in images:
        results = model.predict(
            source=str(img_path),
            conf=0.01,
            iou=iou_thresh,
            imgsz=1024,
            device=0,
            verbose=False,
        )[0]
        preds = []
        im_w, im_h = ground_truths[img_path.name]["im_size"]
        if results.boxes is not None and len(results.boxes) > 0:
            for b in results.boxes:
                coords = b.xyxy[0].cpu().numpy().tolist()
                c = float(b.conf[0].cpu().item())
                bw = coords[2] - coords[0]
                bh = coords[3] - coords[1]
                aspect_ratio = bw / (bh + 1e-6)
                area_norm = (bw * bh) / (im_w * im_h + 1e-6)
                preds.append({
                    "bbox": coords,
                    "conf": c,
                    "aspect_ratio": aspect_ratio,
                    "area_norm": area_norm,
                })
        raw_preds[img_path.name] = preds

    # Now sweep thresholds
    sweep_results = []
    for conf in conf_thresholds:
        tp = 0
        fp = 0
        fp_bg = 0
        fp_pos = 0
        fn = 0
        total_gt = 0

        for img_name, meta in ground_truths.items():
            gts = meta["gt_boxes"]
            total_gt += len(gts)
            is_bg = meta["is_background"]

            # Filter predictions
            filtered_preds = []
            for p in raw_preds[img_name]:
                if p["conf"] < conf:
                    continue
                if not (min_aspect_ratio <= p["aspect_ratio"] <= max_aspect_ratio):
                    continue
                if not (min_area_norm <= p["area_norm"] <= max_area_norm):
                    continue
                filtered_preds.append(p)

            # Match
            matched_gt = set()
            for p in filtered_preds:
                pb = p["bbox"]
                best_iou = 0.0
                best_g_idx = -1
                for g_idx, g in enumerate(gts):
                    if g_idx in matched_gt:
                        continue
                    gb = g["bbox"]
                    ix1 = max(pb[0], gb[0])
                    iy1 = max(pb[1], gb[1])
                    ix2 = min(pb[2], gb[2])
                    iy2 = min(pb[3], gb[3])
                    iw = max(0.0, ix2 - ix1)
                    ih = max(0.0, iy2 - iy1)
                    inter = iw * ih
                    a1 = (pb[2] - pb[0]) * (pb[3] - pb[1])
                    a2 = (gb[2] - gb[0]) * (gb[3] - gb[1])
                    union = a1 + a2 - inter
                    iou = inter / union if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou = iou
                        best_g_idx = g_idx

                if best_iou >= 0.25 and best_g_idx >= 0:
                    matched_gt.add(best_g_idx)
                    tp += 1
                else:
                    fp += 1
                    if is_bg:
                        fp_bg += 1
                    else:
                        fp_pos += 1

            fn += (len(gts) - len(matched_gt))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_gt if total_gt > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        sweep_results.append({
            "conf": conf,
            "tp": tp,
            "fp": fp,
            "fp_bg": fp_bg,
            "fp_pos": fp_pos,
            "fn": fn,
            "total_gt": total_gt,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    return {
        "model": str(weights_path),
        "split": split,
        "total_images": len(images),
        "sweep": sweep_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep confidence on validation split")
    parser.add_argument("--weights", required=True, help="Path to weights .pt")
    parser.add_argument("--split", default="val", help="Split (default: val)")
    parser.add_argument("--min-ar", type=float, default=0.0)
    parser.add_argument("--max-ar", type=float, default=999.0)
    args = parser.parse_args()

    res = run_val_analysis(
        weights_path=Path(args.weights),
        split=args.split,
        min_aspect_ratio=args.min_ar,
        max_aspect_ratio=args.max_ar,
    )
    print(f"Results for {res['model']} on {res['split']} (total images: {res['total_images']}):")
    print(f"{'Conf':<6} | {'TP':<4} | {'FP':<5} | {'FP_bg':<6} | {'FN':<4} | {'Precision':<10} | {'Recall':<8} | {'F1':<6}")
    print("-" * 65)
    for r in res["sweep"]:
        print(f"{r['conf']:<6.2f} | {r['tp']:<4} | {r['fp']:<5} | {r['fp_bg']:<6} | {r['fn']:<4} | {r['precision']:<10.4f} | {r['recall']:<8.4f} | {r['f1']:<6.4f}")
