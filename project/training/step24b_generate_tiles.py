"""Step 24B Phase 3 — High-Resolution Tiled Dataset Generator

Creates a derived, tile-based experimental dataset strictly from:
- images/train -> images/train (tiles)
- images/val   -> images/val (tiles)
ZERO access to TEST split.

Tile resolution: 1024x1024 with 200px overlap along-track.
Strict coordinate remapping and intersection ratio gating.
"""

import json
import os
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
TILED_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24b_tiling"

TILE_SIZE = 1024
STRIDE = 824  # 200px overlap


def generate_tiles_for_split(split: str):
    assert split in ["train", "val"], "Only train and val splits are allowed to be tiled!"

    src_img_dir = CANONICAL_YOLO / "images" / split
    src_lbl_dir = CANONICAL_YOLO / "labels" / split

    dst_img_dir = TILED_DIR / "images" / split
    dst_lbl_dir = TILED_DIR / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(list(src_img_dir.glob("*.png")))
    print(f"Tiling '{split}' split ({len(images)} source swaths)...")

    generated_tiles = 0
    positive_tiles = 0
    negative_tiles = 0
    total_boxes_tiled = 0

    tile_index_map = {}

    for img_path in images:
        stem = img_path.stem
        with Image.open(img_path) as im:
            w, h = im.size

        # Load canonical boxes in pixel coordinates
        lbl_path = src_lbl_dir / f"{stem}.txt"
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
                        gt_boxes.append([x1, y1, x2, y2])

        is_swath_positive = len(gt_boxes) > 0

        # Calculate tiling grid
        x_steps = [0] if w <= TILE_SIZE else list(range(0, w - TILE_SIZE + 1, STRIDE))
        if len(x_steps) > 0 and x_steps[-1] + TILE_SIZE < w:
            x_steps.append(w - TILE_SIZE)

        y_steps = [0] if h <= TILE_SIZE else list(range(0, h - TILE_SIZE + 1, STRIDE))
        if len(y_steps) > 0 and y_steps[-1] + TILE_SIZE < h:
            y_steps.append(h - TILE_SIZE)

        swath_tiles = []
        neg_candidates = []

        for x0 in x_steps:
            for y0 in y_steps:
                x1 = min(w, x0 + TILE_SIZE)
                y1 = min(h, y0 + TILE_SIZE)
                # Adjust if smaller than tile_size
                tw = x1 - x0
                th = y1 - y0

                tile_boxes = []
                for gb in gt_boxes:
                    gx1, gy1, gx2, gy2 = gb
                    orig_area = (gx2 - gx1) * (gy2 - gy1)
                    if orig_area <= 0:
                        continue

                    # Intersection
                    ix1 = max(gx1, x0)
                    iy1 = max(gy1, y0)
                    ix2 = min(gx2, x1)
                    iy2 = min(gy2, y1)

                    if ix2 > ix1 and iy2 > iy1:
                        inter_area = (ix2 - ix1) * (iy2 - iy1)
                        ratio = inter_area / orig_area
                        cx = (gx1 + gx2) / 2.0
                        cy = (gy1 + gy2) / 2.0
                        center_in = (x0 <= cx <= x1) and (y0 <= cy <= y1)

                        if ratio >= 0.40 or (center_in and ratio >= 0.25):
                            # Remap to tile pixel coordinates
                            bx1 = ix1 - x0
                            by1 = iy1 - y0
                            bx2 = ix2 - x0
                            by2 = iy2 - y0

                            # Normalize to tile dimensions
                            n_xc = ((bx1 + bx2) / 2.0) / tw
                            n_yc = ((by1 + by2) / 2.0) / th
                            n_bw = (bx2 - bx1) / tw
                            n_bh = (by2 - by1) / th

                            # Bounds check
                            n_xc = min(max(n_xc, 0.001), 0.999)
                            n_yc = min(max(n_yc, 0.001), 0.999)
                            n_bw = min(max(n_bw, 0.005), 0.999)
                            n_bh = min(max(n_bh, 0.005), 0.999)

                            tile_boxes.append([0, n_xc, n_yc, n_bw, n_bh])

                tile_info = {
                    "source_swath": stem,
                    "crop_box": [x0, y0, x1, y1],
                    "tile_w": tw,
                    "tile_h": th,
                    "boxes": tile_boxes,
                }

                if len(tile_boxes) > 0:
                    swath_tiles.append(tile_info)
                else:
                    neg_candidates.append(tile_info)

        # To keep dataset balanced and manageable:
        # Include all positive tiles
        # Sample negative tiles (e.g. up to 2 per positive swath, up to 2 per negative swath)
        max_negs = 2 if is_swath_positive else 3
        if len(neg_candidates) > max_negs:
            # Pick evenly spaced negative tiles
            indices = [int(i * (len(neg_candidates) - 1) / (max_negs - 1)) for i in range(max_negs)]
            selected_negs = [neg_candidates[i] for i in indices]
        else:
            selected_negs = neg_candidates

        all_selected = swath_tiles + selected_negs

        for t_idx, t in enumerate(all_selected):
            tile_name = f"{stem}_tile_{t_idx:03d}.png"
            x0, y0, x1, y1 = t["crop_box"]

            with Image.open(img_path) as im:
                tile_crop = im.crop((x0, y0, x1, y1))
                # Pad if slightly smaller than 1024x1024
                if tile_crop.size != (TILE_SIZE, TILE_SIZE):
                    new_im = Image.new("L", (TILE_SIZE, TILE_SIZE), color=0)
                    new_im.paste(tile_crop, (0, 0))
                    tile_crop = new_im
                tile_crop.save(dst_img_dir / tile_name)

            lbl_file = dst_lbl_dir / f"{stem}_tile_{t_idx:03d}.txt"
            with open(lbl_file, "w", encoding="utf-8") as lf:
                for b in t["boxes"]:
                    lf.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

            generated_tiles += 1
            if len(t["boxes"]) > 0:
                positive_tiles += 1
                total_boxes_tiled += len(t["boxes"])
            else:
                negative_tiles += 1

            tile_index_map[tile_name] = {
                "source_swath": stem,
                "crop_box": t["crop_box"],
                "box_count": len(t["boxes"]),
            }

    print(f"[{split.upper()}] Generated {generated_tiles} tiles ({positive_tiles} positive, {negative_tiles} negative, {total_boxes_tiled} boxes)")
    return {
        "split": split,
        "total_tiles": generated_tiles,
        "pos_tiles": positive_tiles,
        "neg_tiles": negative_tiles,
        "total_boxes": total_boxes_tiled,
    }


def main():
    TILED_DIR.mkdir(parents=True, exist_ok=True)
    summary_train = generate_tiles_for_split("train")
    summary_val = generate_tiles_for_split("val")

    # Generate tiling data.yaml
    data_yaml_content = f"""path: {str(TILED_DIR).replace(os.sep, '/')}
train: images/train
val: images/val
nc: 1
names:
  0: Ship Debris
"""
    yaml_path = TILED_DIR / "tiling_data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(data_yaml_content)

    manifest = {
        "train": summary_train,
        "val": summary_val,
        "data_yaml": str(yaml_path),
    }
    with open(TILED_DIR / "tiling_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nTiled dataset successfully created at: {TILED_DIR}")
    print(f"Config YAML written to: {yaml_path}")


if __name__ == "__main__":
    main()
