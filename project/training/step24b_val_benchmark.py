"""Step 24B Phase 5 & 6 — Comprehensive Validation Benchmark & Target-Size Breakdown

Evaluates Candidate A (YOLOv8n Acoustic), Candidate B (YOLOv8s Acoustic),
and Candidate C (YOLOv8s Tiled with sliding-window + NMS fusion)
strictly on the 29 canonical validation swaths.

Evaluates across confidence thresholds:
[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

Computes:
- TP, FP, FN, FP_bg (pure background false positives)
- Precision, Recall, F1
- Target-size group recall breakdown:
  * Tiny (<1% area)
  * Small (1-5% area)
  * Medium (5-20% area)
  * Large (>=20% area)
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24b_benchmarks"

CANDIDATES = {
    "CandidateA_YOLOv8n_Acoustic": {
        "weights": REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt",
        "tiled": False,
    },
    "CandidateB_YOLOv8s_Acoustic": {
        "weights": REPO_ROOT / "project" / "training" / "runs" / "step24a_yolov8s_acoustic" / "weights" / "best.pt",
        "tiled": False,
    },
    "CandidateC_YOLOv8s_Tiled": {
        "weights": REPO_ROOT / "project" / "training" / "runs" / "step24b_yolov8s_tiled" / "weights" / "best.pt",
        "tiled": True,
    },
}

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def nms(boxes: List[List[float]], scores: List[float], iou_thresh: float = 0.40) -> List[int]:
    """Applies greedy NMS to merge overlapping bounding boxes."""
    if len(boxes) == 0:
        return []
    boxes_np = np.array(boxes)
    scores_np = np.array(scores)
    x1 = boxes_np[:, 0]
    y1 = boxes_np[:, 1]
    x2 = boxes_np[:, 2]
    y2 = boxes_np[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores_np.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def predict_full_swath(model: YOLO, img_path: Path, conf_thresh: float) -> List[Dict[str, Any]]:
    results = model.predict(
        source=str(img_path),
        conf=conf_thresh,
        iou=0.45,
        imgsz=1024,
        device=0,
        verbose=False,
    )[0]
    preds = []
    if results.boxes is not None and len(results.boxes) > 0:
        for b in results.boxes:
            coords = b.xyxy[0].cpu().numpy().tolist()
            c = float(b.conf[0].cpu().item())
            preds.append({"bbox": coords, "conf": c})
    return preds


def predict_tiled_swath(model: YOLO, img_path: Path, conf_thresh: float) -> List[Dict[str, Any]]:
    with Image.open(img_path) as im:
        w, h = im.size

    tile_size = 1024
    stride = 824

    x_steps = [0] if w <= tile_size else list(range(0, w - tile_size + 1, stride))
    if len(x_steps) > 0 and x_steps[-1] + tile_size < w:
        x_steps.append(w - tile_size)

    y_steps = [0] if h <= tile_size else list(range(0, h - tile_size + 1, stride))
    if len(y_steps) > 0 and y_steps[-1] + tile_size < h:
        y_steps.append(h - tile_size)

    raw_boxes = []
    raw_confs = []

    for x0 in x_steps:
        for y0 in y_steps:
            x1 = min(w, x0 + tile_size)
            y1 = min(h, y0 + tile_size)
            with Image.open(img_path) as im:
                tile = im.crop((x0, y0, x1, y1))
                if tile.size != (tile_size, tile_size):
                    padded = Image.new("L", (tile_size, tile_size), color=0)
                    padded.paste(tile, (0, 0))
                    tile = padded

            res = model.predict(
                source=tile,
                conf=conf_thresh,
                iou=0.45,
                imgsz=tile_size,
                device=0,
                verbose=False,
            )[0]

            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    coords = b.xyxy[0].cpu().numpy().tolist()
                    c = float(b.conf[0].cpu().item())
                    # Remap back to full swath
                    gx1 = coords[0] + x0
                    gy1 = coords[1] + y0
                    gx2 = coords[2] + x0
                    gy2 = coords[3] + y0
                    raw_boxes.append([gx1, gy1, gx2, gy2])
                    raw_confs.append(c)

    if len(raw_boxes) == 0:
        return []

    keep_indices = nms(raw_boxes, raw_confs, iou_thresh=0.40)
    merged = [{"bbox": raw_boxes[k], "conf": raw_confs[k]} for k in keep_indices]
    return merged


def run_benchmark():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = CANONICAL_YOLO / "images" / "val"
    lbl_dir = CANONICAL_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))

    # Load GT
    ground_truths = {}
    total_gt = 0
    bg_images = 0
    all_gts_with_size = []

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
                            sz_grp = "tiny"
                        elif area_norm < 0.05:
                            sz_grp = "small"
                        elif area_norm < 0.20:
                            sz_grp = "medium"
                        else:
                            sz_grp = "large"
                        box_dict = {
                            "bbox": [x1, y1, x2, y2],
                            "area_norm": area_norm,
                            "size_group": sz_grp,
                            "image": img_path.name,
                        }
                        gt_boxes.append(box_dict)
                        all_gts_with_size.append(box_dict)

        is_bg = (len(gt_boxes) == 0)
        if is_bg:
            bg_images += 1
        total_gt += len(gt_boxes)
        ground_truths[img_path.name] = {
            "im_size": (im_w, im_h),
            "gt_boxes": gt_boxes,
            "is_background": is_bg,
        }

    print("=" * 80)
    print(f"STEP 24B PHASE 5 & 6 — VALIDATION BENCHMARK ({len(images)} swaths, {total_gt} GT targets)")
    print(f"GT size distribution: tiny={len([g for g in all_gts_with_size if g['size_group']=='tiny'])}, "
          f"small={len([g for g in all_gts_with_size if g['size_group']=='small'])}, "
          f"medium={len([g for g in all_gts_with_size if g['size_group']=='medium'])}, "
          f"large={len([g for g in all_gts_with_size if g['size_group']=='large'])}")
    print("=" * 80)

    benchmark_results = {}

    for cand_name, cand_info in CANDIDATES.items():
        weights_path = cand_info["weights"]
        is_tiled = cand_info["tiled"]

        print(f"\nBenchmarking {cand_name} (Tiled={is_tiled})...")
        model = YOLO(str(weights_path))

        # Pre-compute raw predictions at conf=0.01
        cached_preds = {}
        for img_path in images:
            if is_tiled:
                preds = predict_tiled_swath(model, img_path, conf_thresh=0.01)
            else:
                preds = predict_full_swath(model, img_path, conf_thresh=0.01)
            cached_preds[img_path.name] = preds

        sweep_list = []
        size_recall_map = {}

        for thresh in THRESHOLDS:
            tp = 0
            fp = 0
            fp_bg = 0
            fn = 0
            detected_gts_idx = set()

            for img_name, meta in ground_truths.items():
                gts = meta["gt_boxes"]
                is_bg = meta["is_background"]
                preds = [p for p in cached_preds[img_name] if p["conf"] >= thresh]

                matched_gt_local = set()
                for p in preds:
                    pb = p["bbox"]
                    best_iou = 0.0
                    best_g_idx = -1
                    for g_idx, gb in enumerate(gts):
                        if g_idx in matched_gt_local:
                            continue
                        gx1, gy1, gx2, gy2 = gb["bbox"]
                        ix1 = max(pb[0], gx1)
                        iy1 = max(pb[1], gy1)
                        ix2 = min(pb[2], gx2)
                        iy2 = min(pb[3], gy2)
                        iw = max(0.0, ix2 - ix1)
                        ih = max(0.0, iy2 - iy1)
                        inter = iw * ih
                        a1 = (pb[2] - pb[0]) * (pb[3] - pb[1])
                        a2 = (gx2 - gx1) * (gy2 - gy1)
                        union = a1 + a2 - inter
                        iou = inter / union if union > 0 else 0.0
                        if iou > best_iou:
                            best_iou = iou
                            best_g_idx = g_idx

                    if best_iou >= 0.25 and best_g_idx >= 0:
                        matched_gt_local.add(best_g_idx)
                        tp += 1
                        detected_gts_idx.add(f"{img_name}_{best_g_idx}")
                    else:
                        fp += 1
                        if is_bg:
                            fp_bg += 1

                fn += (len(gts) - len(matched_gt_local))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / total_gt if total_gt > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            # Target-size breakdown
            size_stats = {}
            for sz in ["tiny", "small", "medium", "large"]:
                sz_gts = [g for g in all_gts_with_size if g["size_group"] == sz]
                if len(sz_gts) == 0:
                    sz_rec = 0.0
                    sz_tp = 0
                else:
                    sz_tp = 0
                    for g_idx, g in enumerate(sz_gts):
                        # check if detected
                        img_name = g["image"]
                        # find local index
                        local_idx = [i for i, lg in enumerate(ground_truths[img_name]["gt_boxes"]) if lg["bbox"] == g["bbox"]][0]
                        if f"{img_name}_{local_idx}" in detected_gts_idx:
                            sz_tp += 1
                    sz_rec = sz_tp / len(sz_gts)
                size_stats[sz] = {
                    "total": len(sz_gts),
                    "detected": sz_tp,
                    "recall": round(sz_rec, 4),
                }

            sweep_list.append({
                "conf": thresh,
                "tp": tp,
                "fp": fp,
                "fp_bg": fp_bg,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "size_recall": size_stats,
            })

        benchmark_results[cand_name] = {
            "weights": str(weights_path),
            "is_tiled": is_tiled,
            "sweep": sweep_list,
        }

        print(f"\n--- {cand_name} Sweep Table ---")
        print(f"{'Conf':<6} | {'TP':<4} | {'FP':<5} | {'FP_bg':<6} | {'FN':<4} | {'Prec':<8} | {'Rec':<8} | {'F1':<8} | {'Small Rec':<10} | {'Med Rec':<10} | {'Lrg Rec':<10}")
        print("-" * 95)
        for s in sweep_list:
            sm_r = s["size_recall"]["small"]["recall"]
            med_r = s["size_recall"]["medium"]["recall"]
            lrg_r = s["size_recall"]["large"]["recall"]
            print(f"{s['conf']:<6.2f} | {s['tp']:<4} | {s['fp']:<5} | {s['fp_bg']:<6} | {s['fn']:<4} | {s['precision']:<8.4f} | {s['recall']:<8.4f} | {s['f1']:<8.4f} | {sm_r:<10.4f} | {med_r:<10.4f} | {lrg_r:<10.4f}")

    out_file = OUTPUT_DIR / "validation_benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    print(f"\nSaved complete benchmark to: {out_file}")


if __name__ == "__main__":
    run_benchmark()
