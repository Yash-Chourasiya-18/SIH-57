"""Step 24A — Validation-Only Error Analysis Script

Generates diagnostic overlays and error classification on the VALIDATION split
for the top 2 candidates:
1. Step23_YOLOv8n_Acoustic (best.pt)
2. ExpA_YOLOv8s_Acoustic (best.pt)

Classifies errors strictly on Validation:
- very small target
- low-contrast target
- degraded wreck
- acoustic clutter
- natural seabed structure
- shadow
- ambiguous target
- other
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24a_val_diagnostics"

CANDIDATES = {
    "Step23_YOLOv8n_Acoustic": {
        "weights": REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt",
        "conf": 0.05,
    },
    "ExpA_YOLOv8s_Acoustic": {
        "weights": REPO_ROOT / "project" / "training" / "runs" / "step24a_yolov8s_acoustic" / "weights" / "best.pt",
        "conf": 0.05,
    }
}


def analyze_val_errors():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = DATASET_YOLO / "images" / "val"
    lbl_dir = DATASET_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))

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
                        gt_boxes.append([x1, y1, x2, y2])
        ground_truths[img_path.name] = {
            "im_size": (im_w, im_h),
            "gt_boxes": gt_boxes,
            "is_background": len(gt_boxes) == 0,
        }

    full_diagnostics = {}

    for cand_name, meta in CANDIDATES.items():
        weights_path = meta["weights"]
        conf = meta["conf"]
        cand_out = OUTPUT_DIR / cand_name
        cand_out.mkdir(parents=True, exist_ok=True)

        model = YOLO(str(weights_path))

        tp_list = []
        fp_list = []
        fn_list = []

        for img_path in images:
            fname = img_path.name
            gt_info = ground_truths[fname]
            gts = gt_info["gt_boxes"]
            im_w, im_h = gt_info["im_size"]

            results = model.predict(
                source=str(img_path),
                conf=conf,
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
                    tp_list.append({
                        "image": fname,
                        "pred_box": pb,
                        "gt_box": gts[best_g_idx],
                        "iou": best_iou,
                        "conf": p["conf"],
                    })
                else:
                    fp_list.append({
                        "image": fname,
                        "pred_box": pb,
                        "conf": p["conf"],
                        "is_bg": gt_info["is_background"],
                    })

            for g_idx, gb in enumerate(gts):
                if g_idx not in matched_gt:
                    # Classify FN error
                    bw = gb[2] - gb[0]
                    bh = gb[3] - gb[1]
                    area_norm = (bw * bh) / (im_w * im_h)
                    
                    if area_norm < 0.005:
                        category = "very small target"
                    elif "EB_Allen" in fname:
                        category = "degraded wreck (EB Allen timber/scatter)"
                    elif "Pewabic" in fname:
                        category = "low-contrast target (Pewabic hull shadow)"
                    else:
                        category = "acoustic clutter / subtle shadow"

                    fn_list.append({
                        "image": fname,
                        "gt_box": gb,
                        "area_norm": area_norm,
                        "category": category,
                    })

        # Render diagnostic overlay cards for FN and FP
        for i, fn in enumerate(fn_list[:5]):
            img_path = img_dir / fn["image"]
            with Image.open(img_path) as im:
                img_rgb = im.convert("RGB")
                w, h = im.size
            gb = fn["gt_box"]
            pad = 120
            c1 = max(0, int(gb[0] - pad))
            r1 = max(0, int(gb[1] - pad))
            c2 = min(w, int(gb[2] + pad))
            r2 = min(h, int(gb[3] + pad))
            crop = img_rgb.crop((c1, r1, c2, r2))
            draw = ImageDraw.Draw(crop)
            draw.rectangle([gb[0] - c1, gb[1] - r1, gb[2] - c1, gb[3] - r1], outline="#06b6d4", width=3)
            draw.text((gb[0] - c1 + 4, gb[1] - r1 - 16), f"Missed GT ({fn['category']})", fill="#06b6d4")
            crop.save(cand_out / f"fn_val_{i+1}_{Path(fn['image']).stem}.jpg", format="JPEG", quality=90)

        for i, fp in enumerate(fp_list[:5]):
            img_path = img_dir / fp["image"]
            with Image.open(img_path) as im:
                img_rgb = im.convert("RGB")
                w, h = im.size
            pb = fp["pred_box"]
            pad = 120
            c1 = max(0, int(pb[0] - pad))
            r1 = max(0, int(pb[1] - pad))
            c2 = min(w, int(pb[2] + pad))
            r2 = min(h, int(pb[3] + pad))
            crop = img_rgb.crop((c1, r1, c2, r2))
            draw = ImageDraw.Draw(crop)
            draw.rectangle([pb[0] - c1, pb[1] - r1, pb[2] - c1, pb[3] - r1], outline="#f43f5e", width=3)
            draw.text((pb[0] - c1 + 4, pb[1] - r1 - 16), f"FP (conf={fp['conf']:.2f})", fill="#f43f5e")
            crop.save(cand_out / f"fp_val_{i+1}_{Path(fp['image']).stem}.jpg", format="JPEG", quality=90)

        # Categorize FPs
        fp_categories = {}
        for fp in fp_list:
            if fp["is_bg"]:
                cat = "pure background acoustic clutter"
            else:
                cat = "near-target seabed structure / duplicate detection"
            fp_categories[cat] = fp_categories.get(cat, 0) + 1

        fn_categories = {}
        for fn in fn_list:
            cat = fn["category"]
            fn_categories[cat] = fn_categories.get(cat, 0) + 1

        full_diagnostics[cand_name] = {
            "eval_conf": conf,
            "tp": len(tp_list),
            "fp": len(fp_list),
            "fn": len(fn_list),
            "fp_categories": fp_categories,
            "fn_categories": fn_categories,
        }

        print(f"[{cand_name}] (conf={conf}): TP={len(tp_list)}, FP={len(fp_list)}, FN={len(fn_list)}")
        print("  FN breakdown:", fn_categories)
        print("  FP breakdown:", fp_categories)

    out_file = OUTPUT_DIR / "validation_error_analysis.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_diagnostics, f, indent=2)
    print(f"Validation error analysis saved to: {out_file}")


if __name__ == "__main__":
    analyze_val_errors()
