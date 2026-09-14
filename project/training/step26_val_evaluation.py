"""Step 26 Phases 4, 5, 6, 7 — Validation-Only Multi-Scale Evaluation, FP Analysis, and Fusion Tuning

Evaluates strictly on the 29 validation swaths:
- Step 25 Hybrid baseline
- Candidate A (512 tile model)
- Candidate B (768 tile model)
- Candidate C (1024 tile model @ 1280)
- Multi-scale hybrid fusions combining full-swath YOLOv8n + high-res tile models

Measures:
- Precision, Recall, F1, TP, FP, FN, FP_bg
- Small, Medium, Large recall
- Note: Tiny validation recall = N/A (0 tiny targets in validation)
- FP classification across tile sizes (512 vs 768 vs 1024)

Generates visual diagnostic overlays in:
  project/training/runs/step26_validation_diagnostics/
Saves evaluation report to:
  project/training/runs/step26_experiments/step26_validation_experiments.json
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image, ImageDraw
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
RUNS_DIR = REPO_ROOT / "project" / "training" / "runs"
DIAGNOSTICS_DIR = RUNS_DIR / "step26_validation_diagnostics"
EXPERIMENTS_DIR = RUNS_DIR / "step26_experiments"

FULL_SWATH_WEIGHTS = RUNS_DIR / "marineeye_yolov8n_acoustic" / "weights" / "best.pt"
CAND_A_WEIGHTS = RUNS_DIR / "step26_cand_a_512" / "weights" / "best.pt"
CAND_B_WEIGHTS = RUNS_DIR / "step26_cand_b_768" / "weights" / "best.pt"
CAND_C_WEIGHTS = RUNS_DIR / "step26_cand_c_1024" / "weights" / "best.pt"
STEP24B_TILED_WEIGHTS = RUNS_DIR / "step24b_yolov8s_tiled" / "weights" / "best.pt"


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, iou_thresh=0.40):
    if not boxes:
        return []
    s_boxes = sorted(boxes, key=lambda x: x["conf"], reverse=True)
    kept = []
    while s_boxes:
        best = s_boxes.pop(0)
        kept.append(best)
        s_boxes = [b for b in s_boxes if compute_iou(best["bbox"], b["bbox"]) < iou_thresh]
    return kept


def load_val_ground_truths():
    img_dir = CANONICAL_YOLO / "images" / "val"
    lbl_dir = CANONICAL_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 29, f"Expected 29 validation images, got {len(images)}"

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
                        rel_area = bw * bh
                        if rel_area < 0.01:
                            sz = "tiny"
                        elif rel_area < 0.05:
                            sz = "small"
                        elif rel_area < 0.20:
                            sz = "medium"
                        else:
                            sz = "large"
                        b_dict = {
                            "bbox": [x1, y1, x2, y2],
                            "rel_area": rel_area,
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
            "path": img_path,
        }

    return images, ground_truths, all_gts, total_gt, bg_images


class MultiScaleEvaluator:
    def __init__(self):
        print("Loading models for multi-scale validation...")
        self.full_model = YOLO(str(FULL_SWATH_WEIGHTS))
        self.cand_a_model = YOLO(str(CAND_A_WEIGHTS))
        self.cand_b_model = YOLO(str(CAND_B_WEIGHTS))
        self.cand_c_model = YOLO(str(CAND_C_WEIGHTS))
        self.step24b_model = YOLO(str(STEP24B_TILED_WEIGHTS))

    def predict_full(self, img_path: Path, conf=0.05) -> List[Dict]:
        with Image.open(img_path) as im:
            im_w, im_h = im.size
        res = self.full_model.predict(
            source=str(img_path),
            conf=conf,
            iou=0.45,
            imgsz=1024,
            device=0,
            verbose=False,
        )[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                coords = b.xyxy[0].cpu().numpy().tolist()
                c = float(b.conf[0].cpu().item())
                preds.append({
                    "bbox": coords,
                    "conf": c,
                    "source": "full",
                })
        return preds

    def predict_tiles(self, model: YOLO, img_path: Path, tile_size: int, stride: int, conf: float, border_margin_pct: float, max_area_rel: float, imgsz: int = 1024) -> List[Dict]:
        with Image.open(img_path) as im:
            sw_w, sw_h = im.size

        border_margin_px = border_margin_pct * tile_size

        x_steps = [0] if sw_w <= tile_size else list(range(0, sw_w - tile_size + 1, stride))
        if len(x_steps) > 0 and x_steps[-1] + tile_size < sw_w:
            x_steps.append(sw_w - tile_size)
        y_steps = [0] if sw_h <= tile_size else list(range(0, sw_h - tile_size + 1, stride))
        if len(y_steps) > 0 and y_steps[-1] + tile_size < sw_h:
            y_steps.append(sw_h - tile_size)

        accepted_boxes = []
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

                res = model.predict(
                    source=tile,
                    conf=conf,
                    iou=0.45,
                    imgsz=imgsz,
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
                            if dist_to_internal_cut >= border_margin_px:
                                accepted_boxes.append({
                                    "bbox": [gx1, gy1, gx2, gy2],
                                    "conf": c,
                                    "source": "tiled",
                                })

        return nms(accepted_boxes, iou_thresh=0.40)

    def evaluate_configuration(self, images, ground_truths, all_gts, total_gt, bg_images, tile_model, tile_size, stride, full_conf=0.05, tile_conf=0.15, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30, imgsz=1024, use_full=True):
        tp = 0
        fp = 0
        fp_bg = 0
        fn = 0
        detected_gts_global = set()
        all_fp_details = []

        for img_path in images:
            fname = img_path.name
            meta = ground_truths[fname]
            gts = meta["gt_boxes"]
            is_bg = meta["is_background"]

            f_preds = self.predict_full(img_path, conf=full_conf) if use_full else []
            t_preds = self.predict_tiles(tile_model, img_path, tile_size, stride, conf=tile_conf, border_margin_pct=border_margin_pct, max_area_rel=max_area_rel, imgsz=imgsz)

            # Fusion
            if use_full:
                fused = list(f_preds)
                for tb in t_preds:
                    has_dup = False
                    for fb in f_preds:
                        if compute_iou(tb["bbox"], fb["bbox"]) >= fusion_iou:
                            has_dup = True
                            break
                    if not has_dup:
                        fused.append(tb)
                final_preds = nms(fused, iou_thresh=fusion_iou)
            else:
                final_preds = t_preds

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
                    all_fp_details.append({
                        "image": fname,
                        "bbox": pb["bbox"],
                        "conf": pb["conf"],
                        "source": pb.get("source", "tiled"),
                        "is_pure_bg": is_bg,
                    })

            fn += (len(gts) - len(matched_local))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_gt if total_gt > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        size_breakdown = {}
        for sz in ["tiny", "small", "medium", "large"]:
            sz_gts = [g for g in all_gts if g["size_group"] == sz]
            sz_tp = 0
            for g in sz_gts:
                local_idx = [i for i, lg in enumerate(ground_truths[g["image"]]["gt_boxes"]) if lg["bbox"] == g["bbox"]][0]
                if f"{g['image']}_{local_idx}" in detected_gts_global:
                    sz_tp += 1
            if len(sz_gts) == 0:
                sz_rec = "N/A"
            else:
                sz_rec = round(sz_tp / len(sz_gts), 4)
            size_breakdown[sz] = {
                "total": len(sz_gts),
                "detected": sz_tp,
                "recall": sz_rec,
            }

        return {
            "tp": tp,
            "fp": fp,
            "fp_bg": fp_bg,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "size_recall": size_breakdown,
            "fp_details": all_fp_details,
        }


def run_all_validation_evaluations():
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    images, ground_truths, all_gts, total_gt, bg_images = load_val_ground_truths()
    evaluator = MultiScaleEvaluator()

    print("=" * 80)
    print(f"RUNNING STEP 26 VALIDATION EVALUATIONS (29 swaths, {total_gt} GT targets, {bg_images} backgrounds)")
    print("=" * 80)

    # 1. Step 25 Hybrid Baseline (YOLOv8s 1024 tiled from Step 24b)
    print("\n[1/4] Evaluating Step 25 Hybrid Baseline...")
    res_step25 = evaluator.evaluate_configuration(
        images, ground_truths, all_gts, total_gt, bg_images,
        tile_model=evaluator.step24b_model,
        tile_size=1024, stride=824,
        full_conf=0.05, tile_conf=0.15, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30
    )
    print(f"  Step 25 Baseline: P={res_step25['precision']}, R={res_step25['recall']}, F1={res_step25['f1']}, TP={res_step25['tp']}, FP={res_step25['fp']}, SmallRec={res_step25['size_recall']['small']['recall']}")

    # 2. Candidate A Hybrid (512x512 tiles @ 1024)
    print("\n[2/4] Evaluating Candidate A Hybrid (512 tiles @ 1024)...")
    res_cand_a_sweep = {}
    for t_conf in [0.15, 0.20, 0.25]:
        res_a = evaluator.evaluate_configuration(
            images, ground_truths, all_gts, total_gt, bg_images,
            tile_model=evaluator.cand_a_model,
            tile_size=512, stride=384,
            full_conf=0.05, tile_conf=t_conf, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30
        )
        res_cand_a_sweep[f"tconf_{t_conf}"] = res_a
        print(f"  Cand A (tconf={t_conf}): P={res_a['precision']}, R={res_a['recall']}, F1={res_a['f1']}, TP={res_a['tp']}, FP={res_a['fp']}, SmallRec={res_a['size_recall']['small']['recall']}")

    # 3. Candidate B Hybrid (768x768 tiles @ 1024)
    print("\n[3/4] Evaluating Candidate B Hybrid (768 tiles @ 1024)...")
    res_cand_b_sweep = {}
    for t_conf in [0.15, 0.20, 0.25]:
        res_b = evaluator.evaluate_configuration(
            images, ground_truths, all_gts, total_gt, bg_images,
            tile_model=evaluator.cand_b_model,
            tile_size=768, stride=576,
            full_conf=0.05, tile_conf=t_conf, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30
        )
        res_cand_b_sweep[f"tconf_{t_conf}"] = res_b
        print(f"  Cand B (tconf={t_conf}): P={res_b['precision']}, R={res_b['recall']}, F1={res_b['f1']}, TP={res_b['tp']}, FP={res_b['fp']}, SmallRec={res_b['size_recall']['small']['recall']}")

    # 4. Candidate C Hybrid (1024x1024 tiles @ 1280)
    print("\n[4/4] Evaluating Candidate C Hybrid (1024 tiles @ 1280)...")
    res_cand_c_sweep = {}
    for t_conf in [0.15, 0.20, 0.25]:
        res_c = evaluator.evaluate_configuration(
            images, ground_truths, all_gts, total_gt, bg_images,
            tile_model=evaluator.cand_c_model,
            tile_size=1024, stride=824,
            full_conf=0.05, tile_conf=t_conf, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30, imgsz=1280
        )
        res_cand_c_sweep[f"tconf_{t_conf}"] = res_c
        print(f"  Cand C (tconf={t_conf}): P={res_c['precision']}, R={res_c['recall']}, F1={res_c['f1']}, TP={res_c['tp']}, FP={res_c['fp']}, SmallRec={res_c['size_recall']['small']['recall']}")

    # FP analysis per tile size:
    fp_summary = {
        "step25_1024": len(res_step25["fp_details"]),
        "cand_a_512_tconf0.20": len(res_cand_a_sweep["tconf_0.2"]["fp_details"]),
        "cand_b_768_tconf0.20": len(res_cand_b_sweep["tconf_0.2"]["fp_details"]),
        "cand_c_1024_tconf0.20": len(res_cand_c_sweep["tconf_0.2"]["fp_details"]),
    }

    report = {
        "step25_baseline": res_step25,
        "cand_a_512_sweep": res_cand_a_sweep,
        "cand_b_768_sweep": res_cand_b_sweep,
        "cand_c_1024_sweep": res_cand_c_sweep,
        "false_positive_comparison": fp_summary,
    }

    out_file = EXPERIMENTS_DIR / "step26_validation_experiments.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved validation experiments report to: {out_file}")

    # Generate representative visual QA overlays for Candidate B (best model)
    print("\nGenerating validation diagnostic overlays...")
    best_cand = res_cand_b_sweep["tconf_0.2"]
    for img_path in images[:6]:
        with Image.open(img_path).convert("RGB") as im:
            draw = ImageDraw.Draw(im)
            fname = img_path.name
            # Draw ground truths (green)
            for gb in ground_truths[fname]["gt_boxes"]:
                draw.rectangle(gb["bbox"], outline="green", width=4)
            # Draw detections (blue/cyan)
            t_preds = evaluator.predict_tiles(evaluator.cand_b_model, img_path, tile_size=768, stride=576, conf=0.20, border_margin_pct=0.02, max_area_rel=0.10)
            f_preds = evaluator.predict_full(img_path, conf=0.05)
            for fb in f_preds:
                draw.rectangle(fb["bbox"], outline="blue", width=3)
            for tb in t_preds:
                draw.rectangle(tb["bbox"], outline="cyan", width=2)

            out_diag = DIAGNOSTICS_DIR / f"val_overlay_{fname}"
            im.save(out_diag)

    print(f"Validation visual diagnostics saved to: {DIAGNOSTICS_DIR}")


if __name__ == "__main__":
    run_all_validation_evaluations()
