"""Step 24A — Comprehensive Validation-Only Evaluation Script

Evaluates all candidate checkpoints strictly on the 29-image VALIDATION split.
Computes:
- Ultralytics mAP50, mAP50-95
- Precision, Recall, F1, TP, FP, FN, pure-background FP (FP_bg), total detections
Across confidence thresholds: [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
DATA_YAML = DATASET_YOLO / "data.yaml"

CANDIDATES = {
    "Step23_YOLOv8n_Acoustic": REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt",
    "ExpA_YOLOv8s_Acoustic": REPO_ROOT / "project" / "training" / "runs" / "step24a_yolov8s_acoustic" / "weights" / "best.pt",
    "ExpB_YOLOv8n_Longer": REPO_ROOT / "project" / "training" / "runs" / "step24a_yolov8n_longer" / "weights" / "best.pt",
    "ExpC_YOLOv8s_Conservative": REPO_ROOT / "project" / "training" / "runs" / "step24a_yolov8s_conservative" / "weights" / "best.pt",
}

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def run_val_eval():
    img_dir = DATASET_YOLO / "images" / "val"
    lbl_dir = DATASET_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 29, f"Expected 29 validation images, got {len(images)}"

    # Load ground truths
    ground_truths = {}
    total_gt = 0
    bg_count = 0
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
                        gt_boxes.append([x1, y1, x2, y2])
        is_bg = (len(gt_boxes) == 0)
        if is_bg:
            bg_count += 1
        total_gt += len(gt_boxes)
        ground_truths[img_path.name] = {
            "im_size": (im_w, im_h),
            "gt_boxes": gt_boxes,
            "is_background": is_bg,
        }

    print(f"Validation split loaded: {len(images)} images ({bg_count} backgrounds, {total_gt} GT targets)\n")

    results_all = {}

    for cand_name, weights_path in CANDIDATES.items():
        if not weights_path.exists():
            print(f"[SKIP] Checkpoint not found: {weights_path}")
            continue

        print("=" * 80)
        print(f"EVALUATING CANDIDATE: {cand_name}")
        print(f"Checkpoint: {weights_path}")
        print("=" * 80)

        model = YOLO(str(weights_path))

        # 1. Ultralytics default val metrics (mAP50, mAP50-95)
        val_metrics = model.val(
            data=str(DATA_YAML),
            split="val",
            imgsz=1024,
            device=0,
            verbose=False,
            plots=False,
        )
        map50 = float(val_metrics.box.map50)
        map50_95 = float(val_metrics.box.map)
        prec_raw = float(val_metrics.box.p[0]) if len(val_metrics.box.p) > 0 else 0.0
        rec_raw = float(val_metrics.box.r[0]) if len(val_metrics.box.r) > 0 else 0.0

        # 2. Raw inference cache at lowest threshold
        raw_preds = {}
        for img_path in images:
            preds = model.predict(
                source=str(img_path),
                conf=0.01,
                iou=0.45,
                imgsz=1024,
                device=0,
                verbose=False,
            )[0]
            boxes = []
            if preds.boxes is not None and len(preds.boxes) > 0:
                for b in preds.boxes:
                    coords = b.xyxy[0].cpu().numpy().tolist()
                    conf = float(b.conf[0].cpu().item())
                    boxes.append({"bbox": coords, "conf": conf})
            raw_preds[img_path.name] = boxes

        # 3. Sweep across thresholds
        sweep_data = []
        for thresh in THRESHOLDS:
            tp = 0
            fp = 0
            fp_bg = 0
            fn = 0
            det_count = 0

            for img_name, meta in ground_truths.items():
                gts = meta["gt_boxes"]
                is_bg = meta["is_background"]
                preds = [p for p in raw_preds[img_name] if p["conf"] >= thresh]
                det_count += len(preds)

                matched_gt = set()
                for p in preds:
                    pb = p["bbox"]
                    best_iou = 0.0
                    best_g_idx = -1
                    for g_idx, gb in enumerate(gts):
                        if g_idx in matched_gt:
                            continue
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

                fn += (len(gts) - len(matched_gt))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / total_gt if total_gt > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            sweep_data.append({
                "conf": thresh,
                "tp": tp,
                "fp": fp,
                "fp_bg": fp_bg,
                "fn": fn,
                "detections": det_count,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            })

        results_all[cand_name] = {
            "weights": str(weights_path),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "raw_val_p": round(prec_raw, 4),
            "raw_val_r": round(rec_raw, 4),
            "sweep": sweep_data,
        }

        print(f"Summary for {cand_name}: mAP50={map50:.4f}, mAP50-95={map50_95:.4f}")
        print(f"{'Conf':<6} | {'TP':<4} | {'FP':<5} | {'FP_bg':<6} | {'FN':<4} | {'Dets':<5} | {'Prec':<8} | {'Rec':<8} | {'F1':<8}")
        print("-" * 75)
        for s in sweep_data:
            print(f"{s['conf']:<6.2f} | {s['tp']:<4} | {s['fp']:<5} | {s['fp_bg']:<6} | {s['fn']:<4} | {s['detections']:<5} | {s['precision']:<8.4f} | {s['recall']:<8.4f} | {s['f1']:<8.4f}")
        print("\n")

    out_file = REPO_ROOT / "project" / "training" / "step24a_val_sweep_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_all, f, indent=2)
    print(f"Saved complete validation sweep to: {out_file}")


if __name__ == "__main__":
    run_val_eval()
