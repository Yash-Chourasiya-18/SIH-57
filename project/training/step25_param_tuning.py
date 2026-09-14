"""Step 25 — Comprehensive Parameter Tuning & Experiment Suite (Phases 2, 3, 4, 5, 6)

Evaluates on the 29 VALIDATION swaths ONLY (zero access to test data).

Conducts controlled experiments for:
- Phase 2: Tiled confidence sweep [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
- Phase 3: Tile border margin filter [0.0, 0.02, 0.05, 0.10]
- Phase 4: IoU duplicate suppression [0.30, 0.40, 0.50]
- Phase 5: Small-target predicted relative area gate [0.05, 0.10, 0.15]
- Phase 6: Top <= 5 combined candidate strategies

Outputs full metric tables and saves results to:
project/training/runs/step25_experiments/
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image

from step24c_hybrid_inference import HybridDetector, compute_iou, nms

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step25_experiments"


def run_experiments():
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

    # Pre-cache raw predictions at low threshold (0.01)
    print("Pre-caching raw predictions for 29 validation swaths...")
    tile_size = 1024
    stride = 824
    raw_cache_full = {}
    raw_cache_tiled_with_coords = {}

    for img_path in images:
        fname = img_path.name
        sw_w, sw_h = ground_truths[fname]["im_size"]
        raw_cache_full[fname] = detector.predict_full_swath(img_path, conf=0.01)

        # Predict tiles with local tile coordinates preserved
        x_steps = [0] if sw_w <= tile_size else list(range(0, sw_w - tile_size + 1, stride))
        if len(x_steps) > 0 and x_steps[-1] + tile_size < sw_w:
            x_steps.append(sw_w - tile_size)
        y_steps = [0] if sw_h <= tile_size else list(range(0, sw_h - tile_size + 1, stride))
        if len(y_steps) > 0 and y_steps[-1] + tile_size < sw_h:
            y_steps.append(sw_h - tile_size)

        swath_tile_preds = []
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
                    conf=0.01,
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

                        # Tile border distances
                        tx1, ty1, tx2, ty2 = coords
                        dist_to_internal_cut = 9999.0
                        if is_left_cut: dist_to_internal_cut = min(dist_to_internal_cut, tx1)
                        if is_right_cut: dist_to_internal_cut = min(dist_to_internal_cut, tile_size - tx2)
                        if is_top_cut: dist_to_internal_cut = min(dist_to_internal_cut, ty1)
                        if is_bottom_cut: dist_to_internal_cut = min(dist_to_internal_cut, tile_size - ty2)

                        swath_tile_preds.append({
                            "bbox": [gx1, gy1, gx2, gy2],
                            "conf": c,
                            "source": "tiled",
                            "area_rel": area_rel,
                            "dist_to_cut": dist_to_internal_cut,
                            "tile_origin": (x0, y0),
                        })

        raw_cache_tiled_with_coords[fname] = swath_tile_preds

    def evaluate_config(
        full_conf: float = 0.05,
        tile_conf: float = 0.15,
        border_margin_pct: float = 0.0,
        max_tile_area_rel: float = 0.10,
        fusion_iou: float = 0.35,
    ) -> Dict[str, Any]:
        margin_px = border_margin_pct * tile_size
        tp = 0
        fp = 0
        fp_bg = 0
        fn = 0
        total_dets = 0
        detected_gts_global = set()

        for fname, meta in ground_truths.items():
            gts = meta["gt_boxes"]
            is_bg = meta["is_background"]

            # Filter full
            f_preds = [p for p in raw_cache_full[fname] if p["conf"] >= full_conf]

            # Filter tiled
            t_candidates = []
            for tp_box in raw_cache_tiled_with_coords[fname]:
                if tp_box["conf"] < tile_conf:
                    continue
                if tp_box["area_rel"] > max_tile_area_rel:
                    continue
                if margin_px > 0 and tp_box["dist_to_cut"] < margin_px:
                    # Suppress tile-border artifact!
                    continue
                t_candidates.append(tp_box)

            # Intra-tile NMS
            t_preds = nms(t_candidates, iou_thresh=0.40)

            # Fuse with full-swath
            fused = list(f_preds)
            for tb in t_preds:
                overlap = False
                for fb in f_preds:
                    if compute_iou(tb["bbox"], fb["bbox"]) >= fusion_iou:
                        overlap = True
                        break
                if not overlap:
                    fused.append(tb)

            final_preds = nms(fused, iou_thresh=fusion_iou)
            total_dets += len(final_preds)

            # Match with GT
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

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_gt if total_gt > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        size_stats = {}
        for sz in ["tiny", "small", "medium", "large"]:
            sz_gts = [g for g in all_gts if g["size_group"] == sz]
            sz_tp = 0
            for g in sz_gts:
                local_idx = [i for i, lg in enumerate(ground_truths[g["image"]]["gt_boxes"]) if lg["bbox"] == g["bbox"]][0]
                if f"{g['image']}_{local_idx}" in detected_gts_global:
                    sz_tp += 1
            sz_rec = sz_tp / len(sz_gts) if len(sz_gts) > 0 else 0.0
            size_stats[sz] = {
                "total": len(sz_gts),
                "detected": sz_tp,
                "recall": round(sz_rec, 4),
            }

        return {
            "full_conf": full_conf,
            "tile_conf": tile_conf,
            "border_margin_pct": border_margin_pct,
            "max_tile_area_rel": max_tile_area_rel,
            "fusion_iou": fusion_iou,
            "tp": tp,
            "fp": fp,
            "fp_bg": fp_bg,
            "fn": fn,
            "total_detections": total_dets,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "size_recall": size_stats,
        }

    # ==========================================
    # PHASE 2: Tiled Confidence Sweep
    # ==========================================
    print("\n" + "=" * 80)
    print("PHASE 2: TILED CONFIDENCE THRESHOLD ANALYSIS (FULL CONF = 0.05)")
    print("=" * 80)
    p2_results = []
    tile_confs = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    print(f"{'Tile Conf':<10} | {'TP':<4} | {'FP':<4} | {'FP_bg':<5} | {'FN':<4} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'Small Rec':<9} | {'Lrg Rec':<8}")
    print("-" * 80)
    for tc in tile_confs:
        res = evaluate_config(full_conf=0.05, tile_conf=tc, border_margin_pct=0.0, max_tile_area_rel=0.10, fusion_iou=0.35)
        p2_results.append(res)
        sm_r = res["size_recall"]["small"]["recall"]
        lg_r = res["size_recall"]["large"]["recall"]
        print(f"{tc:<10.2f} | {res['tp']:<4} | {res['fp']:<4} | {res['fp_bg']:<5} | {res['fn']:<4} | {res['precision']:<7.4f} | {res['recall']:<7.4f} | {res['f1']:<7.4f} | {sm_r:<9.4f} | {lg_r:<8.4f}")

    # ==========================================
    # PHASE 3: Border Margin Filtering
    # ==========================================
    print("\n" + "=" * 80)
    print("PHASE 3: TILE BORDER FILTERING ANALYSIS (FULL CONF = 0.05, TILE CONF = 0.15)")
    print("=" * 80)
    p3_results = []
    margins = [0.0, 0.02, 0.05, 0.10]
    print(f"{'Margin Pct':<10} | {'TP':<4} | {'FP':<4} | {'FP_bg':<5} | {'FN':<4} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'Small Rec':<9} | {'Lrg Rec':<8}")
    print("-" * 80)
    for m in margins:
        res = evaluate_config(full_conf=0.05, tile_conf=0.15, border_margin_pct=m, max_tile_area_rel=0.10, fusion_iou=0.35)
        p3_results.append(res)
        sm_r = res["size_recall"]["small"]["recall"]
        lg_r = res["size_recall"]["large"]["recall"]
        print(f"{m:<10.2f} | {res['tp']:<4} | {res['fp']:<4} | {res['fp_bg']:<5} | {res['fn']:<4} | {res['precision']:<7.4f} | {res['recall']:<7.4f} | {res['f1']:<7.4f} | {sm_r:<9.4f} | {lg_r:<8.4f}")

    # ==========================================
    # PHASE 4: Duplicate IoU Suppression
    # ==========================================
    print("\n" + "=" * 80)
    print("PHASE 4: DUPLICATE IOU SUPPRESSION (FULL CONF = 0.05, TILE CONF = 0.15)")
    print("=" * 80)
    p4_results = []
    ious = [0.30, 0.40, 0.50]
    print(f"{'IoU Thresh':<10} | {'TP':<4} | {'FP':<4} | {'FP_bg':<5} | {'FN':<4} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'Small Rec':<9} | {'Lrg Rec':<8}")
    print("-" * 80)
    for iou_v in ious:
        res = evaluate_config(full_conf=0.05, tile_conf=0.15, border_margin_pct=0.02, max_tile_area_rel=0.10, fusion_iou=iou_v)
        p4_results.append(res)
        sm_r = res["size_recall"]["small"]["recall"]
        lg_r = res["size_recall"]["large"]["recall"]
        print(f"{iou_v:<10.2f} | {res['tp']:<4} | {res['fp']:<4} | {res['fp_bg']:<5} | {res['fn']:<4} | {res['precision']:<7.4f} | {res['recall']:<7.4f} | {res['f1']:<7.4f} | {sm_r:<9.4f} | {lg_r:<8.4f}")

    # ==========================================
    # PHASE 5: Small-Target Area Gate
    # ==========================================
    print("\n" + "=" * 80)
    print("PHASE 5: PREDICTED RELATIVE AREA GATE (FULL CONF = 0.05, TILE CONF = 0.15)")
    print("=" * 80)
    p5_results = []
    area_gates = [0.05, 0.10, 0.15]
    print(f"{'Max Area Rel':<12} | {'TP':<4} | {'FP':<4} | {'FP_bg':<5} | {'FN':<4} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'Small Rec':<9} | {'Lrg Rec':<8}")
    print("-" * 80)
    for ag in area_gates:
        res = evaluate_config(full_conf=0.05, tile_conf=0.15, border_margin_pct=0.02, max_tile_area_rel=ag, fusion_iou=0.40)
        p5_results.append(res)
        sm_r = res["size_recall"]["small"]["recall"]
        lg_r = res["size_recall"]["large"]["recall"]
        print(f"{ag:<12.2f} | {res['tp']:<4} | {res['fp']:<4} | {res['fp_bg']:<5} | {res['fn']:<4} | {res['precision']:<7.4f} | {res['recall']:<7.4f} | {res['f1']:<7.4f} | {sm_r:<9.4f} | {lg_r:<8.4f}")

    # ==========================================
    # PHASE 6: Combined Candidates (<= 5)
    # ==========================================
    print("\n" + "=" * 80)
    print("PHASE 6: TOP 5 COMBINED CANDIDATE STRATEGIES (VALIDATION)")
    print("=" * 80)
    comb_candidates = {
        "Candidate_1_PrecisionFocused": {
            "full_conf": 0.05,
            "tile_conf": 0.20,
            "border_margin_pct": 0.05,
            "max_tile_area_rel": 0.08,
            "fusion_iou": 0.40,
        },
        "Candidate_2_BalancedF1": {
            "full_conf": 0.05,
            "tile_conf": 0.15,
            "border_margin_pct": 0.05,
            "max_tile_area_rel": 0.08,
            "fusion_iou": 0.40,
        },
        "Candidate_3_BorderFiltered_2pct": {
            "full_conf": 0.05,
            "tile_conf": 0.15,
            "border_margin_pct": 0.02,
            "max_tile_area_rel": 0.10,
            "fusion_iou": 0.40,
        },
        "Candidate_4_HighRecall_BorderFiltered": {
            "full_conf": 0.05,
            "tile_conf": 0.12,
            "border_margin_pct": 0.05,
            "max_tile_area_rel": 0.08,
            "fusion_iou": 0.40,
        },
        "Candidate_5_ConservativeTiled": {
            "full_conf": 0.05,
            "tile_conf": 0.25,
            "border_margin_pct": 0.05,
            "max_tile_area_rel": 0.08,
            "fusion_iou": 0.40,
        },
    }

    p6_results = {}
    print(f"{'Candidate Name':<35} | {'TP':<4} | {'FP':<4} | {'FP_bg':<5} | {'FN':<4} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'Small Rec':<9} | {'Lrg Rec':<8}")
    print("-" * 110)
    for name, c_args in comb_candidates.items():
        res = evaluate_config(**c_args)
        p6_results[name] = {"config": c_args, "metrics": res}
        sm_r = res["size_recall"]["small"]["recall"]
        lg_r = res["size_recall"]["large"]["recall"]
        print(f"{name:<35} | {res['tp']:<4} | {res['fp']:<4} | {res['fp_bg']:<5} | {res['fn']:<4} | {res['precision']:<7.4f} | {res['recall']:<7.4f} | {res['f1']:<7.4f} | {sm_r:<9.4f} | {lg_r:<8.4f}")

    all_experiments_data = {
        "phase2_confidence_sweep": p2_results,
        "phase3_border_margin": p3_results,
        "phase4_iou_suppression": p4_results,
        "phase5_area_gate": p5_results,
        "phase6_combined_candidates": p6_results,
    }

    out_json = OUTPUT_DIR / "step25_validation_experiments.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_experiments_data, f, indent=2)
    print(f"\nAll experiments saved to: {out_json}")


if __name__ == "__main__":
    run_experiments()
