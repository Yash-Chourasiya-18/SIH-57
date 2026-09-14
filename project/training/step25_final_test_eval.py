"""Step 25 Phase 9 — Single Final Held-Out Test Evaluation

Evaluates the completely frozen Step 25 hybrid pipeline EXACTLY ONCE on the held-out test split:
- Full model: marineeye_yolov8n_acoustic (conf=0.05)
- Tiled model: step24b_yolov8s_tiled (conf=0.15)
- Border margin: 2% (20.48px) from internal tile cuts
- Area gate: relative box area <= 0.10 of full swath
- Duplicate suppression IoU: 0.30

Evaluates across all 120 test swaths (75 targets across 13 unseen survey sites, 45 backgrounds).
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image

from step24c_hybrid_inference import HybridDetector, compute_iou, nms, FULL_SWATH_WEIGHTS, TILED_WEIGHTS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step25_test_results"


def run_step25_final_test():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = CANONICAL_YOLO / "images" / "test"
    lbl_dir = CANONICAL_YOLO / "labels" / "test"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 120, f"Expected 120 test images, got {len(images)}"

    # Load ground truths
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

    detector = HybridDetector(full_weights=FULL_SWATH_WEIGHTS, tile_weights=TILED_WEIGHTS)

    # Frozen pipeline hyperparameters
    full_conf = 0.05
    tile_conf = 0.15
    border_margin_px = 0.02 * 1024  # 20.48px
    fusion_iou = 0.30
    max_area_rel = 0.10
    tile_size = 1024
    stride = 824

    tp = 0
    fp = 0
    fp_bg = 0
    fn = 0
    clean_tn_bg = 0
    total_detections = 0
    detected_gts_global = set()
    suppressed_border_count = 0
    suppressed_duplicate_count = 0
    all_predictions = []

    print("Executing frozen Step 25 hybrid evaluation across 120 test swaths...")
    for idx, img_path in enumerate(images):
        fname = img_path.name
        meta = ground_truths[fname]
        gts = meta["gt_boxes"]
        is_bg = meta["is_background"]
        sw_w, sw_h = meta["im_size"]

        # 1. Full-swath predictions
        f_preds = detector.predict_full_swath(img_path, conf=full_conf)

        # 2. Tiled predictions with border margin check
        x_steps = [0] if sw_w <= tile_size else list(range(0, sw_w - tile_size + 1, stride))
        if len(x_steps) > 0 and x_steps[-1] + tile_size < sw_w:
            x_steps.append(sw_w - tile_size)
        y_steps = [0] if sw_h <= tile_size else list(range(0, sw_h - tile_size + 1, stride))
        if len(y_steps) > 0 and y_steps[-1] + tile_size < sw_h:
            y_steps.append(sw_h - tile_size)

        accepted_tiles = []
        for x0 in x_steps:
            for y0 in y_steps:
                x1 = min(sw_w, x0 + tile_size)
                y1 = min(sw_h, y0 + tile_size)

                with Image.open(img_path) as im:
                    tile = im.crop((x0, y0, x1, y1))
                    if tile.size != (tile_size, tile_size):
                        padded = Image.new("L", (tile_size, tile_size), color=0)
                        padded.paste(tile, (0, 0))
                        tile = padded

                res = detector.tile_model.predict(
                    source=tile,
                    conf=tile_conf,
                    iou=0.45,
                    imgsz=tile_size,
                    device=0,
                    verbose=False,
                )[0]

                is_left_cut = (x0 > 0)
                is_right_cut = (x1 < sw_w)
                is_top_cut = (y0 > 0)
                is_bottom_cut = (y1 < sw_h)

                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes:
                        coords = b.xyxy[0].cpu().numpy().tolist()
                        c = float(b.conf[0].cpu().item())
                        gx1 = coords[0] + x0
                        gy1 = coords[1] + y0
                        gx2 = coords[2] + x0
                        gy2 = coords[3] + y0
                        bw = gx2 - gx1
                        bh = gy2 - gy1
                        area_rel = (bw * bh) / (sw_w * sw_h + 1e-6)

                        tx1, ty1, tx2, ty2 = coords
                        dist_to_internal_cut = 9999.0
                        if is_left_cut: dist_to_internal_cut = min(dist_to_internal_cut, tx1)
                        if is_right_cut: dist_to_internal_cut = min(dist_to_internal_cut, tile_size - tx2)
                        if is_top_cut: dist_to_internal_cut = min(dist_to_internal_cut, ty1)
                        if is_bottom_cut: dist_to_internal_cut = min(dist_to_internal_cut, tile_size - ty2)

                        if area_rel <= max_area_rel:
                            if dist_to_internal_cut < border_margin_px:
                                suppressed_border_count += 1
                            else:
                                accepted_tiles.append({
                                    "bbox": [gx1, gy1, gx2, gy2],
                                    "conf": c,
                                    "source": "tiled",
                                })

        # Intra-tile NMS
        merged_tiles = nms(accepted_tiles, iou_thresh=0.40)

        # Fuse
        fused = list(f_preds)
        for tb in merged_tiles:
            has_dup = False
            for fb in f_preds:
                if compute_iou(tb["bbox"], fb["bbox"]) >= fusion_iou:
                    has_dup = True
                    suppressed_duplicate_count += 1
                    break
            if not has_dup:
                fused.append(tb)

        final_preds = nms(fused, iou_thresh=fusion_iou)
        total_detections += len(final_preds)

        if is_bg and len(final_preds) == 0:
            clean_tn_bg += 1

        # Record all predictions for mAP calculation
        for pb in final_preds:
            all_predictions.append({
                "image": fname,
                "bbox": pb["bbox"],
                "conf": pb["conf"],
                "source": pb.get("source", "full"),
            })

        matched_local = set()
        for pb in final_preds:
            best_iou = 0.0
            best_g_idx = -1
            for g_idx, gb in enumerate(gts):
                if g_idx in matched_local:
                    continue
                iou = compute_iou(pb["bbox"], gb["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_g_idx = g_idx

            if best_iou >= 0.25 and best_g_idx >= 0:
                matched_local.add(best_g_idx)
                tp += 1
                detected_gts_global.add(f"{fname}_{best_g_idx}")
            else:
                fp += 1
                if is_bg:
                    fp_bg += 1

        fn += (len(gts) - len(matched_local))

        if (idx + 1) % 30 == 0 or (idx + 1) == len(images):
            print(f"  Completed {idx + 1} / {len(images)} swaths (current TP={tp}, FP={fp})...")

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / total_gt if total_gt > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Size breakdown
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

    # Standard mAP calculation across all test predictions
    # Evaluate across IoU thresholds 0.50 to 0.95 (step 0.05)
    def compute_map_metrics(all_pred_list, all_gt_dict):
        iou_thresholds = np.linspace(0.50, 0.95, 10)
        aps = []
        if len(all_pred_list) == 0:
            return 0.0, 0.0

        sorted_preds = sorted(all_pred_list, key=lambda x: x["conf"], reverse=True)

        for iou_th in iou_thresholds:
            tp_list = []
            fp_list = []
            matched_per_img = {img_n: set() for img_n in all_gt_dict}

            for p in sorted_preds:
                img_n = p["image"]
                gts = all_gt_dict[img_n]["gt_boxes"]
                p_box = p["bbox"]

                best_iou = 0.0
                best_gt_idx = -1
                for g_idx, g in enumerate(gts):
                    if g_idx in matched_per_img[img_n]:
                        continue
                    iou = compute_iou(p_box, g["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = g_idx

                if best_iou >= iou_th and best_gt_idx >= 0:
                    matched_per_img[img_n].add(best_gt_idx)
                    tp_list.append(1)
                    fp_list.append(0)
                else:
                    tp_list.append(0)
                    fp_list.append(1)

            tp_cum = np.cumsum(tp_list)
            fp_cum = np.cumsum(fp_list)
            rec_curve = tp_cum / (total_gt + 1e-8)
            prec_curve = tp_cum / (tp_cum + fp_cum + 1e-8)

            r_points = np.linspace(0, 1, 101)
            p_interp = []
            for r in r_points:
                p_above = prec_curve[rec_curve >= r]
                p_interp.append(np.max(p_above) if len(p_above) > 0 else 0.0)
            ap = np.mean(p_interp)
            aps.append(ap)

        map50 = float(aps[0])
        map50_95 = float(np.mean(aps))
        return round(map50, 4), round(map50_95, 4)

    test_map50, test_map50_95 = compute_map_metrics(all_predictions, ground_truths)

    final_results = {
        "step": "25",
        "strategy": "Step25_Optimized_Hybrid",
        "full_model": str(FULL_SWATH_WEIGHTS),
        "tiled_model": str(TILED_WEIGHTS),
        "full_conf": full_conf,
        "tile_conf": tile_conf,
        "border_margin_pct": 0.02,
        "max_tile_area_rel": max_area_rel,
        "fusion_iou": fusion_iou,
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
        "map50": test_map50,
        "map50_95": test_map50_95,
        "total_detections": total_detections,
        "detections_per_image": round(total_detections / len(images), 2),
        "suppressed_border_artifacts": suppressed_border_count,
        "suppressed_duplicates": suppressed_duplicate_count,
        "target_size_performance": size_breakdown,
        "milestone_comparison": {
            "step24b_recall": 0.3067,
            "step24c_recall": 0.3600,
            "step25_recall": round(rec, 4),
            "step24b_fp": 45,
            "step24c_fp": 129,
            "step25_fp": fp,
            "step24b_precision": 0.3382,
            "step24c_precision": 0.1731,
            "step25_precision": round(prec, 4),
            "step24b_f1": 0.3217,
            "step24c_f1": 0.2338,
            "step25_f1": round(f1, 4),
            "step24b_small_recall": 0.1111,
            "step24c_small_recall": 0.5000,
            "step25_small_recall": size_breakdown["small"]["recall"],
            "step24b_large_recall": 0.6364,
            "step24c_large_recall": 0.5909,
            "step25_large_recall": size_breakdown["large"]["recall"],
        }
    }

    out_file = OUTPUT_DIR / "final_step25_test_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    print("\n" + "=" * 80)
    print("STEP 25 FINAL HELD-OUT TEST EVALUATION RESULTS")
    print("=" * 80)
    print(f"Strategy:              {final_results['strategy']}")
    print(f"True Positives (TP):   {tp} / {total_gt} (vs 23 in Step 24B, 27 in Step 24C)")
    print(f"False Positives (FP):  {fp} (vs 129 in Step 24C, only {fp_bg} on pure backgrounds)")
    print(f"False Negatives (FN):  {fn} / {total_gt}")
    print(f"Clean TN Backgrounds:  {clean_tn_bg} / {bg_images} ({final_results['clean_background_percentage']}%)")
    print(f"Precision:             {prec:.4f} (vs 0.1731 in Step 24C)")
    print(f"Recall:                {rec:.4f} (vs 0.3067 in Step 24B, 0.3600 in Step 24C)")
    print(f"F1 Score:              {f1:.4f} (vs 0.2338 in Step 24C)")
    print(f"mAP50:                 {test_map50:.4f}")
    print(f"mAP50-95:              {test_map50_95:.4f}")
    print(f"Suppressed Borders:    {suppressed_border_count} edge artifacts filtered")
    print(f"Suppressed Duplicates: {suppressed_duplicate_count} duplicate detections merged")
    print("\n--- TEST TARGET-SIZE RECALL BREAKDOWN ---")
    for sz, d in size_breakdown.items():
        print(f"  {sz.capitalize():<8}: Recall = {d['recall']:.4f} ({d['detected']}/{d['total']}) | Missed: {d['missed']}")
    print("=" * 80)
    print(f"Report JSON saved to: {out_file}")


if __name__ == "__main__":
    run_step25_final_test()
