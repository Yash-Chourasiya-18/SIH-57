"""Step 24A — Single Final Held-Out Test Evaluation Script

Executes EXACTLY ONCE on the held-out test split (120 swaths, 75 targets, 45 backgrounds).
Evaluates the frozen candidate: Step23_YOLOv8n_Acoustic
At the frozen operating confidence threshold: 0.05
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
WEIGHTS_PATH = REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24a_test_results"


def run_final_test(conf_thresh: float = 0.05):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = DATASET_YOLO / "images" / "test"
    lbl_dir = DATASET_YOLO / "labels" / "test"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 120, f"Expected 120 test images, got {len(images)}"

    # Load ground truths
    ground_truths = {}
    total_gt = 0
    bg_images = 0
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
            bg_images += 1
        total_gt += len(gt_boxes)
        ground_truths[img_path.name] = {
            "im_size": (im_w, im_h),
            "gt_boxes": gt_boxes,
            "is_background": is_bg,
        }

    print(f"Loaded held-out test split: {len(images)} images ({bg_images} backgrounds, {total_gt} targets)")

    model = YOLO(str(WEIGHTS_PATH))

    # 1. Ultralytics test mAP
    val_res = model.val(
        data=str(DATASET_YOLO / "data.yaml"),
        split="test",
        imgsz=1024,
        device=0,
        conf=conf_thresh,
        iou=0.45,
        project=str(OUTPUT_DIR),
        name="ultralytics_test_run",
        exist_ok=True,
    )
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    # 2. Detailed detection analysis at frozen threshold
    tp = 0
    fp = 0
    fp_bg = 0
    fn = 0
    tn_bg = 0  # pure-background images correctly with zero detections

    for img_path in images:
        preds = model.predict(
            source=str(img_path),
            conf=conf_thresh,
            iou=0.45,
            imgsz=1024,
            device=0,
            verbose=False,
        )[0]
        meta = ground_truths[img_path.name]
        gts = meta["gt_boxes"]
        is_bg = meta["is_background"]

        pred_boxes = []
        if preds.boxes is not None and len(preds.boxes) > 0:
            for b in preds.boxes:
                coords = b.xyxy[0].cpu().numpy().tolist()
                pred_boxes.append(coords)

        if is_bg and len(pred_boxes) == 0:
            tn_bg += 1

        matched_gt = set()
        for pb in pred_boxes:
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

    final_report = {
        "candidate": "Step23_YOLOv8n_Acoustic",
        "weights": str(WEIGHTS_PATH),
        "split": "test",
        "conf_threshold": conf_thresh,
        "total_test_images": len(images),
        "total_gt_targets": total_gt,
        "background_images_total": bg_images,
        "tp": tp,
        "fp": fp,
        "fp_pure_background": fp_bg,
        "fn": fn,
        "tn_background_clean": tn_bg,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
    }

    out_file = OUTPUT_DIR / "final_test_evaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST EVALUATION RESULT")
    print("=" * 70)
    print(f"Candidate:           {final_report['candidate']}")
    print(f"Confidence:          {conf_thresh}")
    print(f"True Positives (TP): {tp} / {total_gt}")
    print(f"False Positives(FP): {fp} (only {fp_bg} on pure background swaths)")
    print(f"False Negatives(FN): {fn}")
    print(f"Clean TN Backgrounds:{tn_bg} / {bg_images} ({tn_bg/bg_images*100:.1f}%)")
    print(f"Precision:           {prec:.4f}")
    print(f"Recall:              {rec:.4f}")
    print(f"F1 Score:            {f1:.4f}")
    print(f"mAP@50:              {map50:.4f}")
    print(f"mAP@50-95:           {map50_95:.4f}")
    print("=" * 70)
    print(f"Report JSON saved to: {out_file}")


if __name__ == "__main__":
    run_final_test(conf_thresh=0.05)
