"""Step 24B Phase 8 — Single Final Held-Out Test Evaluation Script

Runs EXACTLY ONCE on the frozen candidate:
Candidate A (YOLOv8n Acoustic) at frozen confidence threshold: 0.05.

Evaluates on the 120 held-out test swaths (75 targets, 45 pure backgrounds).
Computes:
- TP, FP, FN, TN
- Precision, Recall, F1, mAP50, mAP50-95
- Test Recall breakdown across target-size groups:
  * Tiny (<1% area)
  * Small (1-5% area)
  * Medium (5-20% area)
  * Large (>=20% area)
"""

import json
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
WEIGHTS_PATH = REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24b_test_results"


def run_step24b_test(conf_thresh: float = 0.05):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = CANONICAL_YOLO / "images" / "test"
    lbl_dir = CANONICAL_YOLO / "labels" / "test"
    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 120, f"Expected 120 test images, got {len(images)}"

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

    print(f"Loaded held-out test split: {len(images)} images ({bg_images} backgrounds, {total_gt} targets)")
    print(f"Target size counts: tiny={len([g for g in all_gts if g['size_group']=='tiny'])}, "
          f"small={len([g for g in all_gts if g['size_group']=='small'])}, "
          f"medium={len([g for g in all_gts if g['size_group']=='medium'])}, "
          f"large={len([g for g in all_gts if g['size_group']=='large'])}")

    model = YOLO(str(WEIGHTS_PATH))

    # Ultralytics val run on test
    val_res = model.val(
        data=str(CANONICAL_YOLO / "data.yaml"),
        split="test",
        imgsz=1024,
        device=0,
        conf=conf_thresh,
        iou=0.45,
        project=str(OUTPUT_DIR),
        name="test_val_run",
        exist_ok=True,
    )
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    # Detailed threshold evaluation
    tp = 0
    fp = 0
    fp_bg = 0
    fn = 0
    tn_bg = 0
    detected_gts_global = set()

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

        matched_gt_local = set()
        for pb in pred_boxes:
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
                detected_gts_global.add(f"{img_path.name}_{best_g_idx}")
            else:
                fp += 1
                if is_bg:
                    fp_bg += 1

        fn += (len(gts) - len(matched_gt_local))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / total_gt if total_gt > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Size group recall breakdown
    size_breakdown = {}
    for sz in ["tiny", "small", "medium", "large"]:
        sz_gts = [g for g in all_gts if g["size_group"] == sz]
        if len(sz_gts) == 0:
            sz_rec = 0.0
            sz_tp = 0
        else:
            sz_tp = 0
            for g_idx, g in enumerate(sz_gts):
                img_name = g["image"]
                local_idx = [i for i, lg in enumerate(ground_truths[img_name]["gt_boxes"]) if lg["bbox"] == g["bbox"]][0]
                if f"{img_name}_{local_idx}" in detected_gts_global:
                    sz_tp += 1
            sz_rec = sz_tp / len(sz_gts)
        size_breakdown[sz] = {
            "total_targets": len(sz_gts),
            "detected_targets": sz_tp,
            "missed_targets": len(sz_gts) - sz_tp,
            "recall": round(sz_rec, 4),
        }

    final_report = {
        "candidate": "CandidateA_YOLOv8n_Acoustic",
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
        "clean_background_percentage": round(tn_bg / bg_images * 100, 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "target_size_performance": size_breakdown,
    }

    out_file = OUTPUT_DIR / "final_step24b_test_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 70)
    print("STEP 24B FINAL HELD-OUT TEST EVALUATION RESULT")
    print("=" * 70)
    print(f"Candidate:             {final_report['candidate']}")
    print(f"Confidence Threshold:  {conf_thresh}")
    print(f"True Positives (TP):   {tp} / {total_gt}")
    print(f"False Positives (FP):  {fp} (only {fp_bg} on pure background swaths)")
    print(f"False Negatives (FN):  {fn}")
    print(f"Clean TN Backgrounds:  {tn_bg} / {bg_images} ({final_report['clean_background_percentage']}%)")
    print(f"Precision:             {prec:.4f}")
    print(f"Recall:                {rec:.4f}")
    print(f"F1 Score:              {f1:.4f}")
    print(f"mAP@50:                {map50:.4f}")
    print(f"mAP@50-95:             {map50_95:.4f}")
    print("\n--- TARGET-SIZE RECALL BREAKDOWN ---")
    for sz, data in size_breakdown.items():
        print(f"  {sz.capitalize():<8}: Recall = {data['recall']:.4f} ({data['detected_targets']}/{data['total_targets']}) | Missed: {data['missed_targets']}")
    print("=" * 70)
    print(f"Report JSON saved to: {out_file}")


if __name__ == "__main__":
    run_step24b_test(conf_thresh=0.05)
