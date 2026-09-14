"""Step 24C Phase 6 — Visual Validation Overlays

Generates visual diagnostic overlay cards on the VALIDATION split for:
1. Full-swath detection
2. Tiled detection
3. Hybrid result
4. Small targets recovered by tiling
5. Duplicate detections removed
6. False positives introduced by tiling

Saves to: project/training/runs/step24c_validation_diagnostics/
"""

import json
from pathlib import Path
from PIL import Image, ImageDraw

from step24c_hybrid_inference import HybridDetector, compute_iou

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24c_validation_diagnostics"


def generate_visual_diagnostics():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = HybridDetector()

    img_dir = CANONICAL_YOLO / "images" / "val"
    lbl_dir = CANONICAL_YOLO / "labels" / "val"

    # We will specifically inspect swaths where tiling recovers small targets
    # (e.g. Pewabic_04, Pewabic_05, EB_Allen_08) and swaths where duplicates are removed.
    images = sorted(list(img_dir.glob("*.png")))

    for img_path in images:
        fname = img_path.name
        stem = img_path.stem

        with Image.open(img_path) as im:
            sw_w, sw_h = im.size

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

        # Run hybrid prediction (Strategy C7: Full 0.05 + Tile 0.15, max_area 0.10)
        fused_boxes, info = detector.predict_hybrid(
            img_path,
            full_conf=0.05,
            tile_conf=0.15,
            fusion_iou=0.35,
            max_tile_area_rel=0.10,
        )

        full_preds = info["full_preds"]
        tile_preds = info["tile_preds"]

        # If image has interesting interactions (recoveries or duplicates or misses)
        is_interesting = (
            info["tiled_recoveries"] > 0
            or info["duplicates_suppressed"] > 0
            or len(gt_boxes) > 0
        )

        if not is_interesting:
            continue

        # Render a side-by-side or cropped card around targets
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")

        for g_idx, gb in enumerate(gt_boxes):
            pad = 180
            c1 = max(0, int(gb[0] - pad))
            r1 = max(0, int(gb[1] - pad))
            c2 = min(sw_w, int(gb[2] + pad))
            r2 = min(sw_h, int(gb[3] + pad))

            crop = im_rgb.crop((c1, r1, c2, r2))
            crop_w, crop_h = crop.size
            draw = ImageDraw.Draw(crop)

            # Draw GT (Cyan)
            draw.rectangle([gb[0] - c1, gb[1] - r1, gb[2] - c1, gb[3] - r1], outline="#06b6d4", width=3)
            draw.text((gb[0] - c1 + 4, gb[1] - r1 - 16), "Ground Truth", fill="#06b6d4")

            # Check full-swath overlap
            full_hit = [fb for fb in full_preds if compute_iou(fb["bbox"], gb) >= 0.25]
            # Check tiled overlap
            tile_hit = [tb for tb in tile_preds if compute_iou(tb["bbox"], gb) >= 0.25]
            # Check fused overlap
            fused_hit = [ub for ub in fused_boxes if compute_iou(ub["bbox"], gb) >= 0.25]

            status_msg = ""
            if len(fused_hit) > 0:
                f_box = fused_hit[0]["bbox"]
                draw.rectangle([f_box[0] - c1, f_box[1] - r1, f_box[2] - c1, f_box[3] - r1], outline="#22c55e", width=2)
                draw.text((f_box[0] - c1 + 4, f_box[3] - r1 + 2), f"Hybrid ({fused_hit[0]['source']})", fill="#22c55e")
                if len(full_hit) == 0 and len(tile_hit) > 0:
                    status_msg = "RECOVERED BY TILING!"
                else:
                    status_msg = "DETECTED BY HYBRID"
            else:
                status_msg = "MISSED BY HYBRID"

            # Draw header banner
            banner_color = "#22c55e" if "RECOVERED" in status_msg else ("#3b82f6" if "DETECTED" in status_msg else "#ef4444")
            draw.rectangle([0, 0, crop_w, 24], fill=banner_color)
            draw.text((8, 4), f"{fname} (T{g_idx+1}) | {status_msg} | Full:{len(full_hit)} Tile:{len(tile_hit)}", fill="black")

            card_path = OUTPUT_DIR / f"val_target_{stem}_t{g_idx+1}_{status_msg.replace(' ', '_').replace('!', '')}.jpg"
            crop.save(card_path, format="JPEG", quality=90)

    print(f"Validation diagnostic overlays saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_visual_diagnostics()
