"""Step 26 Phase 2 — Controlled Native-Resolution Tile Dataset Generator

Generates and benchmarks 3 controlled tile configurations:
- Config A: 512x512 tiles with 128px overlap (stride 384)
- Config B: 768x768 tiles with 192px overlap (stride 576)
- Config C: 1024x1024 tiles with 200px overlap (stride 824)

Evaluates exclusively on TRAIN and VAL splits (Zero access to TEST).
Outputs datasets to:
  project/training/runs/step26_tiling/config_a_512/
  project/training/runs/step26_tiling/config_b_768/
  project/training/runs/step26_tiling/config_c_1024/

Saves metadata report to:
  project/training/runs/step26_tiling/tile_configurations_report.json
"""

import json
from pathlib import Path
from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
TILING_ROOT = REPO_ROOT / "project" / "training" / "runs" / "step26_tiling"

CONFIGS = {
    "config_a_512": {
        "tile_size": 512,
        "stride": 384,
        "overlap": 128,
        "description": "512x512 high-resolution tiles (128px overlap)"
    },
    "config_b_768": {
        "tile_size": 768,
        "stride": 576,
        "overlap": 192,
        "description": "768x768 balanced tiles (192px overlap)"
    },
    "config_c_1024": {
        "tile_size": 1024,
        "stride": 824,
        "overlap": 200,
        "description": "1024x1024 contextual tiles (200px overlap)"
    },
}


def process_split_for_config(split: str, config_name: str, tile_size: int, stride: int, base_dir: Path):
    assert split in ["train", "val"], "Strict leak-prevention: Only train and val splits can be processed!"
    
    src_img_dir = CANONICAL_YOLO / "images" / split
    src_lbl_dir = CANONICAL_YOLO / "labels" / split
    
    dst_img_dir = base_dir / "images" / split
    dst_lbl_dir = base_dir / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(list(src_img_dir.glob("*.png")))
    
    total_tiles = 0
    pos_tiles = 0
    neg_tiles = 0
    total_boxes = 0
    tiny_boxes = 0
    small_boxes = 0
    medium_boxes = 0
    large_boxes = 0
    truncated_boxes = 0
    valid_labels = True

    for img_path in images:
        stem = img_path.stem
        with Image.open(img_path) as im:
            sw_w, sw_h = im.size

        lbl_path = src_lbl_dir / f"{stem}.txt"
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
                        rel_area = bw * bh
                        gt_boxes.append({
                            "bbox": [x1, y1, x2, y2],
                            "rel_area": rel_area,
                            "orig_area": (x2 - x1) * (y2 - y1),
                        })

        is_swath_positive = len(gt_boxes) > 0

        # Compute sliding window coordinates
        x_steps = [0] if sw_w <= tile_size else list(range(0, sw_w - tile_size + 1, stride))
        if len(x_steps) > 0 and x_steps[-1] + tile_size < sw_w:
            x_steps.append(sw_w - tile_size)
        y_steps = [0] if sw_h <= tile_size else list(range(0, sw_h - tile_size + 1, stride))
        if len(y_steps) > 0 and y_steps[-1] + tile_size < sw_h:
            y_steps.append(sw_h - tile_size)

        swath_pos_tiles = []
        swath_neg_tiles = []

        for x0 in x_steps:
            for y0 in y_steps:
                x1 = min(sw_w, x0 + tile_size)
                y1 = min(sw_h, y0 + tile_size)
                tw = x1 - x0
                th = y1 - y0

                tile_boxes = []
                for gb in gt_boxes:
                    gx1, gy1, gx2, gy2 = gb["bbox"]
                    orig_a = gb["orig_area"]
                    if orig_a <= 0:
                        continue

                    # Intersection
                    ix1 = max(gx1, x0)
                    iy1 = max(gy1, y0)
                    ix2 = min(gx2, x1)
                    iy2 = min(gy2, y1)

                    if ix2 > ix1 and iy2 > iy1:
                        inter_a = (ix2 - ix1) * (iy2 - iy1)
                        ratio = inter_a / orig_a
                        cx = (gx1 + gx2) / 2.0
                        cy = (gy1 + gy2) / 2.0
                        center_in = (x0 <= cx <= x1) and (y0 <= cy <= y1)

                        # Inclusion criterion
                        if ratio >= 0.35 or (center_in and ratio >= 0.20):
                            bx1 = ix1 - x0
                            by1 = iy1 - y0
                            bx2 = ix2 - x0
                            by2 = iy2 - y0

                            n_xc = ((bx1 + bx2) / 2.0) / tw
                            n_yc = ((by1 + by2) / 2.0) / th
                            n_bw = (bx2 - bx1) / tw
                            n_bh = (by2 - by1) / th

                            # Check label validity
                            if not (0.0 < n_xc < 1.0 and 0.0 < n_yc < 1.0 and 0.0 < n_bw <= 1.0 and 0.0 < n_bh <= 1.0):
                                valid_labels = False

                            n_xc = min(max(n_xc, 0.001), 0.999)
                            n_yc = min(max(n_yc, 0.001), 0.999)
                            n_bw = min(max(n_bw, 0.005), 0.999)
                            n_bh = min(max(n_bh, 0.005), 0.999)

                            is_truncated = (ratio < 0.95)
                            tile_boxes.append({
                                "box": [0, n_xc, n_yc, n_bw, n_bh],
                                "is_truncated": is_truncated,
                                "rel_area": gb["rel_area"],
                            })

                t_info = {
                    "crop_box": [x0, y0, x1, y1],
                    "tile_w": tw,
                    "tile_h": th,
                    "boxes": tile_boxes,
                }
                if len(tile_boxes) > 0:
                    swath_pos_tiles.append(t_info)
                else:
                    swath_neg_tiles.append(t_info)

        # Balanced negative tile sampling
        max_negs = 2 if is_swath_positive else 3
        if len(swath_neg_tiles) > max_negs:
            indices = [int(i * (len(swath_neg_tiles) - 1) / (max_negs - 1)) for i in range(max_negs)]
            selected_negs = [swath_neg_tiles[i] for i in indices]
        else:
            selected_negs = swath_neg_tiles

        all_selected = swath_pos_tiles + selected_negs

        for t_idx, t in enumerate(all_selected):
            tile_name = f"{stem}_tile_{t_idx:03d}.png"
            x0, y0, x1, y1 = t["crop_box"]

            with Image.open(img_path) as im:
                crop = im.crop((x0, y0, x1, y1))
                if crop.size != (tile_size, tile_size):
                    padded = Image.new("L", (tile_size, tile_size), color=0)
                    padded.paste(crop, (0, 0))
                    crop = padded
                crop.save(dst_img_dir / tile_name)

            lbl_file = dst_lbl_dir / f"{stem}_tile_{t_idx:03d}.txt"
            with open(lbl_file, "w", encoding="utf-8") as lf:
                for b in t["boxes"]:
                    vals = b["box"]
                    lf.write(f"{vals[0]} {vals[1]:.6f} {vals[2]:.6f} {vals[3]:.6f} {vals[4]:.6f}\n")

            total_tiles += 1
            if len(t["boxes"]) > 0:
                pos_tiles += 1
                total_boxes += len(t["boxes"])
                for b in t["boxes"]:
                    if b["is_truncated"]:
                        truncated_boxes += 1
                    ra = b["rel_area"]
                    if ra < 0.01:
                        tiny_boxes += 1
                    elif ra < 0.05:
                        small_boxes += 1
                    elif ra < 0.20:
                        medium_boxes += 1
                    else:
                        large_boxes += 1
            else:
                neg_tiles += 1

    truncation_rate = (truncated_boxes / total_boxes) if total_boxes > 0 else 0.0

    return {
        "split": split,
        "total_tiles": total_tiles,
        "positive_tiles": pos_tiles,
        "negative_tiles": neg_tiles,
        "total_target_boxes": total_boxes,
        "tiny_targets": tiny_boxes,
        "small_targets": small_boxes,
        "medium_targets": medium_boxes,
        "large_targets": large_boxes,
        "truncated_targets": truncated_boxes,
        "truncation_rate": round(truncation_rate, 4),
        "label_validity": "VALID" if valid_labels else "INVALID",
    }


def create_dataset_yaml(base_dir: Path, config_name: str):
    yaml_content = f"""# MarineEye Step 26 Derived Tiled Dataset: {config_name}
path: {base_dir.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: ship_debris
"""
    yaml_path = base_dir / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    return yaml_path


def generate_all_tile_configs():
    TILING_ROOT.mkdir(parents=True, exist_ok=True)
    report = {}

    print("=" * 70)
    print("PHASE 2 — CONTROLLED NATIVE-RESOLUTION TILE GENERATION")
    print("=" * 70)

    for cfg_key, cfg in CONFIGS.items():
        print(f"\nProcessing {cfg_key}: {cfg['description']}...")
        cfg_dir = TILING_ROOT / cfg_key
        train_stats = process_split_for_config("train", cfg_key, cfg["tile_size"], cfg["stride"], cfg_dir)
        val_stats = process_split_for_config("val", cfg_key, cfg["tile_size"], cfg["stride"], cfg_dir)
        yaml_path = create_dataset_yaml(cfg_dir, cfg_key)

        report[cfg_key] = {
            "config": cfg,
            "dataset_yaml": str(yaml_path),
            "train": train_stats,
            "val": val_stats,
            "combined": {
                "total_tiles": train_stats["total_tiles"] + val_stats["total_tiles"],
                "positive_tiles": train_stats["positive_tiles"] + val_stats["positive_tiles"],
                "negative_tiles": train_stats["negative_tiles"] + val_stats["negative_tiles"],
                "total_boxes": train_stats["total_target_boxes"] + val_stats["total_target_boxes"],
                "tiny_boxes": train_stats["tiny_targets"] + val_stats["tiny_targets"],
                "small_boxes": train_stats["small_targets"] + val_stats["small_targets"],
                "truncation_rate": round((train_stats["truncated_targets"] + val_stats["truncated_targets"]) / (train_stats["total_target_boxes"] + val_stats["total_target_boxes"] + 1e-8), 4),
            }
        }

        print(f"  [Train] {train_stats['total_tiles']} tiles ({train_stats['positive_tiles']} pos, {train_stats['negative_tiles']} neg) | Boxes: {train_stats['total_target_boxes']} (Tiny: {train_stats['tiny_targets']}, Small: {train_stats['small_targets']}) | Truncation: {train_stats['truncation_rate']*100:.1f}%")
        print(f"  [Val]   {val_stats['total_tiles']} tiles ({val_stats['positive_tiles']} pos, {val_stats['negative_tiles']} neg) | Boxes: {val_stats['total_target_boxes']} (Tiny: {val_stats['tiny_targets']}, Small: {val_stats['small_targets']}) | Truncation: {val_stats['truncation_rate']*100:.1f}%")

    report_path = TILING_ROOT / "tile_configurations_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nTiling configurations report saved to: {report_path}")


if __name__ == "__main__":
    generate_all_tile_configs()
