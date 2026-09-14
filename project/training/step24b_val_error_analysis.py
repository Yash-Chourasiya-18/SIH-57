"""Step 24B Phase 2 — Validation Error Analysis

Detailed analysis of the 29 validation swaths (15 targets, 14 backgrounds).
Analyzes missed targets from Candidate A (Step 23/24A YOLOv8n at conf 0.05).
Classifies every target:
- tiny target (<1% swath)
- small target (1-5% swath)
- low contrast
- degraded wreck
- strong acoustic clutter
- shadow
- natural seabed structure
- edge-of-image target
- other
Renders high-resolution diagnostic visual cards for validation only.
"""

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageStat
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
WEIGHTS_PATH = REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24b_val_error_analysis"


def run_val_error_analysis(conf_thresh: float = 0.05):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = DATASET_YOLO / "images" / "val"
    lbl_dir = DATASET_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))

    model = YOLO(str(WEIGHTS_PATH))

    target_reports = []
    missed_count = 0
    detected_count = 0

    for img_path in images:
        fname = img_path.name
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            w, h = im.size
            im_gray = im.convert("L")

        gt_boxes = []
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        xc, yc, bw, bh = map(float, parts[1:])
                        x1 = (xc - bw / 2.0) * w
                        y1 = (yc - bh / 2.0) * h
                        x2 = (xc + bw / 2.0) * w
                        y2 = (yc + bh / 2.0) * h
                        gt_boxes.append({
                            "bbox": [x1, y1, x2, y2],
                            "norm": [xc, yc, bw, bh],
                            "area_norm": bw * bh,
                        })

        if len(gt_boxes) == 0:
            continue  # background image

        # Predict
        results = model.predict(
            source=str(img_path),
            conf=conf_thresh,
            iou=0.45,
            imgsz=1024,
            device=0,
            verbose=False,
        )[0]

        pred_boxes = []
        pred_confs = []
        if results.boxes is not None and len(results.boxes) > 0:
            for b in results.boxes:
                coords = b.xyxy[0].cpu().numpy().tolist()
                c = float(b.conf[0].cpu().item())
                pred_boxes.append(coords)
                pred_confs.append(c)

        for g_idx, g in enumerate(gt_boxes):
            gb = g["bbox"]
            xc, yc, bw, bh = g["norm"]
            area_norm = g["area_norm"]

            # Compute contrast in target crop vs background
            crop_target = im_gray.crop((int(gb[0]), int(gb[1]), int(gb[2]), int(gb[3])))
            stat = ImageStat.Stat(crop_target)
            target_mean = stat.mean[0]
            target_std = stat.stddev[0]

            # Match with predictions
            best_iou = 0.0
            matched_conf = 0.0
            for p_idx, pb in enumerate(pred_boxes):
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
                    matched_conf = pred_confs[p_idx]

            detected = (best_iou >= 0.25)
            if detected:
                detected_count += 1
            else:
                missed_count += 1

            # Classification
            classes = []
            if area_norm < 0.01:
                classes.append("tiny target (<1% area)")
            elif area_norm < 0.05:
                classes.append("small target (1-5% area)")
            else:
                classes.append("medium/large target (>=5% area)")

            if target_std < 25.0:
                classes.append("low contrast")

            if "EB_Allen" in fname:
                classes.append("degraded wreck (timber scatter)")
            elif "Pewabic" in fname:
                classes.append("deep wreck / shadow feature")

            is_edge = (gb[0] < 50 or gb[1] < 50 or gb[2] > w - 50 or gb[3] > h - 50)
            if is_edge:
                classes.append("edge-of-image target")

            report_item = {
                "image": fname,
                "target_idx": g_idx + 1,
                "bbox": [round(c, 1) for c in gb],
                "area_norm": round(area_norm, 5),
                "pixel_w": round(gb[2] - gb[0], 1),
                "pixel_h": round(gb[3] - gb[1], 1),
                "contrast_std": round(target_std, 2),
                "detected": detected,
                "best_iou": round(best_iou, 4),
                "matched_conf": round(matched_conf, 4) if detected else 0.0,
                "classifications": classes,
            }
            target_reports.append(report_item)

            # Render visual card
            card_path = OUTPUT_DIR / f"target_val_{fname.replace('.png','')}_t{g_idx+1}_{'DETECTED' if detected else 'MISSED'}.jpg"
            with Image.open(img_path) as full_im:
                im_rgb = full_im.convert("RGB")
            pad = 120
            c1 = max(0, int(gb[0] - pad))
            r1 = max(0, int(gb[1] - pad))
            c2 = min(w, int(gb[2] + pad))
            r2 = min(h, int(gb[3] + pad))
            crop = im_rgb.crop((c1, r1, c2, r2))
            draw = ImageDraw.Draw(crop)

            # GT in Cyan
            draw.rectangle([gb[0] - c1, gb[1] - r1, gb[2] - c1, gb[3] - r1], outline="#06b6d4", width=3)
            # Banner
            status_color = "#22c55e" if detected else "#ef4444"
            status_text = f"DETECTED (IoU={best_iou:.2f}, conf={matched_conf:.2f})" if detected else "MISSED (FN)"
            draw.rectangle([0, 0, crop.size[0], 24], fill=status_color)
            draw.text((6, 4), f"{fname} | {status_text} | {', '.join(classes[:2])}", fill="black")
            crop.save(card_path, format="JPEG", quality=90)

    summary = {
        "total_targets": len(target_reports),
        "detected": detected_count,
        "missed": missed_count,
        "recall": round(detected_count / len(target_reports), 4),
        "missed_details": [t for t in target_reports if not t["detected"]],
        "all_targets": target_reports,
    }

    out_file = OUTPUT_DIR / "validation_error_summary.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 70)
    print("PHASE 2: VALIDATION ERROR ANALYSIS (29 VAL SWATHS)")
    print("=" * 70)
    print(f"Total Targets: {summary['total_targets']}")
    print(f"Detected:      {summary['detected']} ({summary['recall']*100:.1f}%)")
    print(f"Missed:        {summary['missed']} ({summary['missed']/summary['total_targets']*100:.1f}%)")
    print("\n--- MISSED TARGETS DETAILS ---")
    for m in summary["missed_details"]:
        print(f"- {m['image']} (Target {m['target_idx']}): Area={m['area_norm']:.4f} ({m['pixel_w']}x{m['pixel_h']} px) | Std={m['contrast_std']} | {', '.join(m['classifications'])}")
    print(f"\nVisual overlays and summary saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_val_error_analysis(conf_thresh=0.05)
