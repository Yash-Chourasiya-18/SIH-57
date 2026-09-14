"""Step 24C Phase 8 — Single Final Held-Out Test Evaluation

Runs the completely frozen hybrid strategy EXACTLY ONCE on the held-out test split:
- Full-swath model: marineeye_yolov8n_acoustic (conf=0.05)
- Tiled model: step24b_yolov8s_tiled (conf=0.15, max_tile_area_rel=0.10)
- Fusion IoU: 0.35

Evaluates across all 120 test swaths (75 targets across 13 unseen survey sites, 45 backgrounds).
Computes:
- TP, FP, FN, clean TN backgrounds
- Precision, Recall, F1
- Recall breakdown across target sizes (Tiny, Small, Medium, Large)
- Comparison with Step 24B full-swath model
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image

from step24c_hybrid_inference import (
    HybridDetector,
    compute_iou,
    FULL_SWATH_WEIGHTS,
    TILED_WEIGHTS,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24c_test_results"


def run_final_test_evaluation():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = CANONICAL_YOLO / "images" / "test"
    lbl_dir = CANONICAL_YOLO / "labels" / "test"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 120, f"Expected 120 test images, got {len(images)}"

    # Load ground truths and size groups
    ground_truths = {}
    total_gt = 0
    bg_images = 0
    all_gts = []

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
                        area_norm = bw * bh
                        if area_norm < 0.01:
                            sz = "tiny"
                        elif area_norm < 0.05:
                            sz = "small"
                        elif area_norm < 0.20:
                            sz = "medium"
                        else:
                            sz = "large"
                        b_dict = {
                            "bbox": [x1, y1, x2, y2],
                            "area_norm": area_norm,
                            "size_group": sz,
                            "image": img_path.name,
                        }
                        gt_boxes.append(b_dict)
                        all_gts.append(b_dict)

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
    print(f"Target size counts: tiny={len([g for g in all_gts if g['size_group']=='tiny'])}, "
          f"small={len([g for g in all_gts if g['size_group']=='small'])}, "
          f"medium={len([g for g in all_gts if g['size_group']=='medium'])}, "
          f"large={len([g for g in all_gts if g['size_group']=='large'])}")

    detector = HybridDetector()

    tp = 0
    fp = 0
    fp_bg = 0
    fn = 0
    clean_tn_bg = 0
    total_detections = 0
    detected_gts_global = set()
    total_tiled_recoveries = 0
    total_duplicates_suppressed = 0

    print("\nRunning single final evaluation on 120 test swaths...")
    for idx, img_path in enumerate(images):
        fname = img_path.name
        meta = ground_truths[fname]
        gts = meta["gt_boxes"]
        is_bg = meta["is_background"]

        # Run frozen Strategy C7
        fused_preds, info = detector.predict_hybrid(
            img_path,
            full_conf=0.05,
            tile_conf=0.15,
            fusion_iou=0.35,
            max_tile_area_rel=0.10,
        )

        total_detections += len(fused_preds)
        total_tiled_recoveries += info["tiled_recoveries"]
        total_duplicates_suppressed += info["duplicates_suppressed"]

        if is_bg and len(fused_preds) == 0:
            clean_tn_bg += 1

        matched_gt_local = set()
        for pb in fused_preds:
            best_iou = 0.0
            best_g_idx = -1
            for g_idx, gb in enumerate(gts):
                if g_idx in matched_gt_local:
                    continue
                iou = compute_iou(pb["bbox"], gb["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_g_idx = g_idx

            if best_iou >= 0.25 and best_g_idx >= 0:
                matched_gt_local.add(best_g_idx)
                tp += 1
                detected_gts_global.add(f"{fname}_{best_g_idx}")
            else:
                fp += 1
                if is_bg:
                    fp_bg += 1

        fn += (len(gts) - len(matched_gt_local))

        if (idx + 1) % 30 == 0 or (idx + 1) == len(images):
            print(f"  Processed {idx + 1} / {len(images)} test swaths (current TP={tp}, FP={fp})...")

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / total_gt if total_gt > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Target-size breakdown
    size_breakdown = {}
    for sz in ["tiny", "small", "medium", "large"]:
        sz_gts = [g for g in all_gts if g["size_group"] == sz]
        sz_tp = 0
        for g in sz_gts:
            local_idx = [i for i, lg in enumerate(ground_truths[g["image"]]["gt_boxes"]) if lg["bbox"] == g["bbox"]][0]
            if f"{g['image']}_{local_idx}" in detected_gts_global:
                sz_tp += 1
        sz_rec = sz_tp / len(sz_gts) if len(sz_gts) > 0 else 0.0
        size_breakdown[sz] = {
            "total": len(sz_gts),
            "detected": sz_tp,
            "missed": len(sz_gts) - sz_tp,
            "recall": round(sz_rec, 4),
        }

    final_report = {
        "candidate": "Step24C_Hybrid_Strategy_C7",
        "full_model": str(FULL_SWATH_WEIGHTS),
        "tiled_model": str(TILED_WEIGHTS),
        "full_conf": 0.05,
        "tile_conf": 0.15,
        "fusion_iou": 0.35,
        "max_tile_area_rel": 0.10,
        "total_test_images": len(images),
        "total_gt_targets": total_gt,
        "background_images_total": bg_images,
        "tp": tp,
        "fp": fp,
        "fp_pure_background": fp_bg,
        "fn": fn,
        "clean_tn_backgrounds": clean_tn_bg,
        "clean_background_percentage": round(clean_tn_bg / bg_images * 100, 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "total_detections": total_detections,
        "detections_per_image": round(total_detections / len(images), 2),
        "tiled_recoveries_count": total_tiled_recoveries,
        "duplicates_suppressed_count": total_duplicates_suppressed,
        "target_size_performance": size_breakdown,
        "step24b_comparison": {
            "step24b_recall": 0.3067,
            "step24c_recall": round(rec, 4),
            "step24b_tp": 23,
            "step24c_tp": tp,
            "step24b_fp": 45,
            "step24c_fp": fp,
            "step24b_f1": 0.3217,
            "step24c_f1": round(f1, 4),
            "step24b_small_recall": 0.1111,
            "step24c_small_recall": size_breakdown["small"]["recall"],
            "step24b_large_recall": 0.6364,
            "step24c_large_recall": size_breakdown["large"]["recall"],
        }
    }

    out_file = OUTPUT_DIR / "final_step24c_test_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 80)
    print("STEP 24C FINAL HELD-OUT TEST EVALUATION RESULTS")
    print("=" * 80)
    print(f"Strategy:              {final_report['candidate']}")
    print(f"True Positives (TP):   {tp} / {total_gt} (vs 23 in Step 24B)")
    print(f"False Positives (FP):  {fp} (vs 45 in Step 24B, only {fp_bg} on pure backgrounds)")
    print(f"False Negatives (FN):  {fn} / {total_gt} (vs 52 in Step 24B)")
    print(f"Clean TN Backgrounds:  {clean_tn_bg} / {bg_images} ({final_report['clean_background_percentage']}%)")
    print(f"Precision:             {prec:.4f} (vs 0.3382 in Step 24B)")
    print(f"Recall:                {rec:.4f} (vs 0.3067 in Step 24B)")
    print(f"F1 Score:              {f1:.4f} (vs 0.3217 in Step 24B)")
    print("\n--- TEST TARGET-SIZE RECALL BREAKDOWN ---")
    for sz, d in size_breakdown.items():
        print(f"  {sz.capitalize():<8}: Recall = {d['recall']:.4f} ({d['detected']}/{d['total']}) | Missed: {d['missed']}")
    print("=" * 80)
    print(f"Report JSON saved to: {out_file}")


if __name__ == "__main__":
    run_final_test_evaluation()
