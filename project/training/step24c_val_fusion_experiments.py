"""Step 24C Phase 3, 4, 5 — Validation-Only Fusion Experiments

Runs controlled fusion strategies on the 29 validation swaths:
- Strategy A: Full-swath only (conf 0.05)
- Strategy B: Tiled only (conf 0.05, 0.10, 0.15, 0.20)
- Strategy C: Hybrid fusion rules:
  * C1: Full 0.05 + Tile 0.10
  * C2: Full 0.05 + Tile 0.15
  * C3: Full 0.05 + Tile 0.20
  * C4: Full 0.10 + Tile 0.10
  * C5: Full 0.10 + Tile 0.15
  * C6 (Size-aware): Full 0.05 + Tile 0.10 (Tile pred area < 0.10 of swath)
  * C7 (Size-aware): Full 0.05 + Tile 0.15 (Tile pred area < 0.10 of swath)
  * C8 (Size-aware): Full 0.05 + Tile 0.20 (Tile pred area < 0.10 of swath)

Computes:
- TP, FP, FN, Precision, Recall, F1
- FP on pure background swaths (FP_bg)
- Detections per image
- Target-size recall breakdown (Tiny, Small, Medium, Large)
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image

from step24c_hybrid_inference import HybridDetector, compute_iou

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24c_fusion_benchmarks"


def evaluate_strategies():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = CANONICAL_YOLO / "images" / "val"
    lbl_dir = CANONICAL_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 29, f"Expected 29 validation images, got {len(images)}"

    # Load GT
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

    detector = HybridDetector()

    # Pre-cache raw full-swath and tiled predictions at low thresholds
    print("Pre-caching full-swath and tiled predictions for 29 validation images...")
    cache_full = {}
    cache_tile = {}
    for img_path in images:
        cache_full[img_path.name] = detector.predict_full_swath(img_path, conf=0.01)
        cache_tile[img_path.name] = detector.predict_tiled(img_path, conf=0.01)

    # Strategy definitions
    strategies = {
        "Strategy_A_Full_Only_0.05": {
            "type": "full_only",
            "full_conf": 0.05,
        },
        "Strategy_B_Tile_Only_0.05": {
            "type": "tile_only",
            "tile_conf": 0.05,
        },
        "Strategy_B_Tile_Only_0.10": {
            "type": "tile_only",
            "tile_conf": 0.10,
        },
        "Strategy_B_Tile_Only_0.15": {
            "type": "tile_only",
            "tile_conf": 0.15,
        },
        "Strategy_C1_Hybrid_F0.05_T0.10": {
            "type": "hybrid",
            "full_conf": 0.05,
            "tile_conf": 0.10,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 1.0,
        },
        "Strategy_C2_Hybrid_F0.05_T0.15": {
            "type": "hybrid",
            "full_conf": 0.05,
            "tile_conf": 0.15,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 1.0,
        },
        "Strategy_C3_Hybrid_F0.05_T0.20": {
            "type": "hybrid",
            "full_conf": 0.05,
            "tile_conf": 0.20,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 1.0,
        },
        "Strategy_C4_Hybrid_F0.10_T0.10": {
            "type": "hybrid",
            "full_conf": 0.10,
            "tile_conf": 0.10,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 1.0,
        },
        "Strategy_C5_Hybrid_F0.10_T0.15": {
            "type": "hybrid",
            "full_conf": 0.10,
            "tile_conf": 0.15,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 1.0,
        },
        "Strategy_C6_SizeAware_F0.05_T0.10": {
            "type": "hybrid",
            "full_conf": 0.05,
            "tile_conf": 0.10,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 0.10,  # only keep small/medium tiled detections
        },
        "Strategy_C7_SizeAware_F0.05_T0.15": {
            "type": "hybrid",
            "full_conf": 0.05,
            "tile_conf": 0.15,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 0.10,
        },
        "Strategy_C8_SizeAware_F0.05_T0.20": {
            "type": "hybrid",
            "full_conf": 0.05,
            "tile_conf": 0.20,
            "fusion_iou": 0.35,
            "max_tile_area_rel": 0.10,
        },
    }

    results = {}

    print("\nEvaluating fusion strategies...")
    for strat_name, cfg in strategies.items():
        tp = 0
        fp = 0
        fp_bg = 0
        fn = 0
        total_detections = 0
        detected_gts_global = set()

        for img_path in images:
            fname = img_path.name
            meta = ground_truths[fname]
            gts = meta["gt_boxes"]
            is_bg = meta["is_background"]
            sw_w, sw_h = meta["im_size"]

            # Filter predictions according to strategy
            if cfg["type"] == "full_only":
                preds = [p for p in cache_full[fname] if p["conf"] >= cfg["full_conf"]]
            elif cfg["type"] == "tile_only":
                preds = [p for p in cache_tile[fname] if p["conf"] >= cfg["tile_conf"]]
            elif cfg["type"] == "hybrid":
                f_preds = [p for p in cache_full[fname] if p["conf"] >= cfg["full_conf"]]
                t_preds = [p for p in cache_tile[fname] if p["conf"] >= cfg["tile_conf"]]
                
                # Size gating on tiled detections
                max_area = cfg.get("max_tile_area_rel", 1.0)
                valid_t_preds = []
                for tp_box in t_preds:
                    bw = tp_box["bbox"][2] - tp_box["bbox"][0]
                    bh = tp_box["bbox"][3] - tp_box["bbox"][1]
                    area_rel = (bw * bh) / (sw_w * sw_h + 1e-6)
                    if area_rel <= max_area:
                        valid_t_preds.append(tp_box)

                # Fusion
                fused = list(f_preds)
                fusion_iou = cfg["fusion_iou"]
                for tp_box in valid_t_preds:
                    tb = tp_box["bbox"]
                    overlap = False
                    for fb in f_preds:
                        if compute_iou(tb, fb["bbox"]) >= fusion_iou:
                            overlap = True
                            break
                    if not overlap:
                        fused.append(tp_box)
                preds = fused

            total_detections += len(preds)

            # Match against GT
            matched_gt_local = set()
            for pb in preds:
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

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_gt if total_gt > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        dets_per_img = total_detections / len(images)

        # Target-size breakdown
        size_stats = {}
        for sz in ["tiny", "small", "medium", "large"]:
            sz_gts = [g for g in all_gts if g["size_group"] == sz]
            if len(sz_gts) == 0:
                sz_rec = 0.0
                sz_tp = 0
            else:
                sz_tp = 0
                for g in sz_gts:
                    local_idx = [i for i, lg in enumerate(ground_truths[g["image"]]["gt_boxes"]) if lg["bbox"] == g["bbox"]][0]
                    if f"{g['image']}_{local_idx}" in detected_gts_global:
                        sz_tp += 1
                sz_rec = sz_tp / len(sz_gts)
            size_stats[sz] = {
                "total": len(sz_gts),
                "detected": sz_tp,
                "recall": round(sz_rec, 4),
            }

        results[strat_name] = {
            "config": cfg,
            "tp": tp,
            "fp": fp,
            "fp_bg": fp_bg,
            "fn": fn,
            "total_detections": total_detections,
            "dets_per_image": round(dets_per_img, 2),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "size_recall": size_stats,
        }

    # Print summary table
    print("\n" + "=" * 115)
    print(f"{'Strategy':<35} | {'TP':<4} | {'FP':<4} | {'FP_bg':<5} | {'FN':<4} | {'Dets/Im':<7} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'Small Rec':<9} | {'Lrg Rec':<8}")
    print("=" * 115)
    for name, r in results.items():
        sm_r = r["size_recall"]["small"]["recall"]
        lg_r = r["size_recall"]["large"]["recall"]
        print(f"{name:<35} | {r['tp']:<4} | {r['fp']:<4} | {r['fp_bg']:<5} | {r['fn']:<4} | {r['dets_per_image']:<7} | {r['precision']:<7.4f} | {r['recall']:<7.4f} | {r['f1']:<7.4f} | {sm_r:<9.4f} | {lg_r:<8.4f}")
    print("=" * 115)

    out_file = OUTPUT_DIR / "validation_fusion_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {out_file}")
    return results


if __name__ == "__main__":
    evaluate_strategies()
