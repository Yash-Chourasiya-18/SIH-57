"""Step 25 Phase 7 — Validation Visual QA Script

Generates detailed visual QA overlays on the VALIDATION split showing:
1. Full-swath detections
2. Tiled detections
3. Final merged hybrid detections
4. Recovered small targets (e.g. Pewabic_04, Pewabic_05)
5. Removed tile-border false positives (suppressed by the 2% margin filter)
6. Removed duplicates (suppressed by IoU 0.30)
7. Remaining false positives

Saves under: project/training/runs/step25_validation_diagnostics/
"""

import json
from pathlib import Path
from PIL import Image, ImageDraw

from step24c_hybrid_inference import HybridDetector, compute_iou, nms

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step25_validation_diagnostics"


def generate_validation_qa():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = HybridDetector()

    img_dir = CANONICAL_YOLO / "images" / "val"
    lbl_dir = CANONICAL_YOLO / "labels" / "val"
    images = sorted(list(img_dir.glob("*.png")))

    tile_size = 1024
    stride = 824
    border_margin_px = 0.02 * tile_size  # 20.48 px
    fusion_iou = 0.30
    max_area_rel = 0.10

    qa_summary = []

    for img_path in images:
        fname = img_path.name
        stem = img_path.stem

        with Image.open(img_path) as im:
            sw_w, sw_h = im.size
            im_rgb = im.convert("RGB")

        # Load GT
        lbl_path = lbl_dir / f"{stem}.txt"
        gt_boxes = []
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        xc, yc, bw, bh = map(float, parts[1:])
                        x1 = (xc - bw / 2.0) * sw_w
                        y1 = (yc - bh / 2.0) * sw_h
                        x2 = (xc + bw / 2.0) * sw_w
                        y2 = (yc + bh / 2.0) * sw_h
                        gt_boxes.append([x1, y1, x2, y2])

        # 1. Full-swath predictions
        full_preds = detector.predict_full_swath(img_path, conf=0.05)

        # 2. Tiled predictions with border margin check
        x_steps = [0] if sw_w <= tile_size else list(range(0, sw_w - tile_size + 1, stride))
        if len(x_steps) > 0 and x_steps[-1] + tile_size < sw_w:
            x_steps.append(sw_w - tile_size)
        y_steps = [0] if sw_h <= tile_size else list(range(0, sw_h - tile_size + 1, stride))
        if len(y_steps) > 0 and y_steps[-1] + tile_size < sw_h:
            y_steps.append(sw_h - tile_size)

        accepted_tile_preds = []
        suppressed_border_preds = []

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
                    conf=0.15,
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

                        item = {
                            "bbox": [gx1, gy1, gx2, gy2],
                            "conf": c,
                            "area_rel": area_rel,
                            "dist_to_cut": dist_to_internal_cut,
                        }

                        if area_rel <= max_area_rel:
                            if dist_to_internal_cut < border_margin_px:
                                suppressed_border_preds.append(item)
                            else:
                                accepted_tile_preds.append(item)

        # Merge
        merged_tiles = nms(accepted_tile_preds, iou_thresh=0.40)
        fused = list(full_preds)
        suppressed_duplicates = []
        recovered_small = []

        for tb in merged_tiles:
            has_dup = False
            for fb in full_preds:
                if compute_iou(tb["bbox"], fb["bbox"]) >= fusion_iou:
                    has_dup = True
                    suppressed_duplicates.append(tb)
                    break
            if not has_dup:
                fused.append(tb)
                recovered_small.append(tb)

        final_preds = nms(fused, iou_thresh=fusion_iou)

        # Render visualizations for swaths with targets or interesting actions
        if len(gt_boxes) > 0 or len(suppressed_border_preds) > 0 or len(suppressed_duplicates) > 0:
            for g_idx, gb in enumerate(gt_boxes):
                pad = 160
                c1 = max(0, int(gb[0] - pad))
                r1 = max(0, int(gb[1] - pad))
                c2 = min(sw_w, int(gb[2] + pad))
                r2 = min(sw_h, int(gb[3] + pad))
                crop = im_rgb.crop((c1, r1, c2, r2))
                draw = ImageDraw.Draw(crop)

                # Ground truth in Cyan
                draw.rectangle([gb[0] - c1, gb[1] - r1, gb[2] - c1, gb[3] - r1], outline="#06b6d4", width=3)
                draw.text((gb[0] - c1 + 4, gb[1] - r1 - 16), "Ground Truth", fill="#06b6d4")

                # Match final preds
                hit = False
                for p in final_preds:
                    if compute_iou(p["bbox"], gb) >= 0.25:
                        hit = True
                        pb = p["bbox"]
                        draw.rectangle([pb[0] - c1, pb[1] - r1, pb[2] - c1, pb[3] - r1], outline="#22c55e", width=2)
                        draw.text((pb[0] - c1 + 4, pb[3] - r1 + 2), f"Final Detection (conf={p['conf']:.2f})", fill="#22c55e")

                # Header banner
                status_color = "#22c55e" if hit else "#ef4444"
                status_label = "DETECTED (HYBRID SUCCESS)" if hit else "MISSED (FN)"
                draw.rectangle([0, 0, crop.size[0], 24], fill=status_color)
                draw.text((8, 4), f"{fname} | {status_label}", fill="black")

                out_card = OUTPUT_DIR / f"qa_val_{stem}_t{g_idx+1}_{'DETECTED' if hit else 'MISSED'}.jpg"
                crop.save(out_card, format="JPEG", quality=90)

            # Render an overview card showing border suppression if applicable
            if len(suppressed_border_preds) > 0:
                sb = suppressed_border_preds[0]["bbox"]
                pad = 120
                c1 = max(0, int(sb[0] - pad))
                r1 = max(0, int(sb[1] - pad))
                c2 = min(sw_w, int(sb[2] + pad))
                r2 = min(sw_h, int(sb[3] + pad))
                crop = im_rgb.crop((c1, r1, c2, r2))
                draw = ImageDraw.Draw(crop)
                draw.rectangle([sb[0] - c1, sb[1] - r1, sb[2] - c1, sb[3] - r1], outline="#a855f7", width=2)
                draw.rectangle([0, 0, crop.size[0], 24], fill="#a855f7")
                draw.text((8, 4), f"SUPPRESSED TILE BORDER ARTIFACT ({fname})", fill="white")
                crop.save(OUTPUT_DIR / f"suppressed_border_{stem}.jpg", format="JPEG", quality=90)

    print(f"Validation Visual QA completed. Artifacts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_validation_qa()
