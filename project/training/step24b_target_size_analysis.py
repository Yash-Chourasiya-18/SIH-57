"""Step 24B Phase 1 — Dataset / Target-Size Analysis

Analyzes TRAIN and VALIDATION splits ONLY.
Strictly does NOT touch or open TEST images/labels.

Calculates:
- Positive / negative image counts
- Bounding boxes count
- Bbox width, height, area, aspect-ratio distributions (normalized coordinates & approximate pixel sizes)
- Size categories:
  * Tiny: area_norm < 0.01 (less than 1% of swath area)
  * Small: 0.01 <= area_norm < 0.05
  * Medium: 0.05 <= area_norm < 0.20
  * Large: area_norm >= 0.20
- Image aspect-ratio and resolution distribution (shows effects of downsampling to 1024x1024)
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step24b_analysis"


def analyze_target_sizes():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val"]

    results = {}
    all_boxes = []

    for split in splits:
        img_dir = DATASET_YOLO / "images" / split
        lbl_dir = DATASET_YOLO / "labels" / split
        images = sorted(list(img_dir.glob("*.png")))

        pos_images = 0
        neg_images = 0
        boxes = []
        image_shapes = []

        for img_path in images:
            with Image.open(img_path) as im:
                w, h = im.size
            image_shapes.append((w, h))

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            img_boxes = []
            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            xc, yc, bw, bh = map(float, parts[1:])
                            area_norm = bw * bh
                            ar = bw / (bh + 1e-6)
                            pixel_w = bw * w
                            pixel_h = bh * h
                            pixel_area = pixel_w * pixel_h
                            img_boxes.append({
                                "image": img_path.name,
                                "xc": xc,
                                "yc": yc,
                                "bw": bw,
                                "bh": bh,
                                "area_norm": area_norm,
                                "aspect_ratio": ar,
                                "pixel_w": pixel_w,
                                "pixel_h": pixel_h,
                                "pixel_area": pixel_area,
                                "img_w": w,
                                "img_h": h,
                            })

            if len(img_boxes) > 0:
                pos_images += 1
                boxes.extend(img_boxes)
            else:
                neg_images += 1

        areas = [b["area_norm"] for b in boxes]
        widths = [b["bw"] for b in boxes]
        heights = [b["bh"] for b in boxes]
        ars = [b["aspect_ratio"] for b in boxes]
        img_ars = [s[0] / s[1] for s in image_shapes]

        # Categorize
        tiny = [b for b in boxes if b["area_norm"] < 0.01]
        small = [b for b in boxes if 0.01 <= b["area_norm"] < 0.05]
        medium = [b for b in boxes if 0.05 <= b["area_norm"] < 0.20]
        large = [b for b in boxes if b["area_norm"] >= 0.20]

        results[split] = {
            "total_images": len(images),
            "pos_images": pos_images,
            "neg_images": neg_images,
            "total_boxes": len(boxes),
            "image_dims_sample": image_shapes[:5],
            "image_aspect_ratio_mean": float(np.mean(img_ars)),
            "image_aspect_ratio_min": float(np.min(img_ars)),
            "image_aspect_ratio_max": float(np.max(img_ars)),
            "area_norm_mean": float(np.mean(areas)),
            "area_norm_median": float(np.median(areas)),
            "area_norm_min": float(np.min(areas)),
            "area_norm_max": float(np.max(areas)),
            "width_mean": float(np.mean(widths)),
            "height_mean": float(np.mean(heights)),
            "aspect_ratio_mean": float(np.mean(ars)),
            "size_breakdown": {
                "tiny_count": len(tiny),
                "tiny_pct": round(len(tiny) / len(boxes) * 100, 2),
                "small_count": len(small),
                "small_pct": round(len(small) / len(boxes) * 100, 2),
                "medium_count": len(medium),
                "medium_pct": round(len(medium) / len(boxes) * 100, 2),
                "large_count": len(large),
                "large_pct": round(len(large) / len(boxes) * 100, 2),
            },
        }
        all_boxes.extend(boxes)

    # Combined Train + Val statistics
    comb_boxes = len(all_boxes)
    comb_tiny = [b for b in all_boxes if b["area_norm"] < 0.01]
    comb_small = [b for b in all_boxes if 0.01 <= b["area_norm"] < 0.05]
    comb_medium = [b for b in all_boxes if 0.05 <= b["area_norm"] < 0.20]
    comb_large = [b for b in all_boxes if b["area_norm"] >= 0.20]

    results["train_plus_val_combined"] = {
        "total_images": results["train"]["total_images"] + results["val"]["total_images"],
        "total_boxes": comb_boxes,
        "tiny": {"count": len(comb_tiny), "pct": round(len(comb_tiny) / comb_boxes * 100, 2)},
        "small": {"count": len(comb_small), "pct": round(len(comb_small) / comb_boxes * 100, 2)},
        "medium": {"count": len(comb_medium), "pct": round(len(comb_medium) / comb_boxes * 100, 2)},
        "large": {"count": len(comb_large), "pct": round(len(comb_large) / comb_boxes * 100, 2)},
    }

    out_json = OUTPUT_DIR / "target_size_analysis.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=" * 70)
    print("PHASE 1: TARGET-SIZE ANALYSIS (TRAIN + VAL ONLY)")
    print("=" * 70)
    for sp in ["train", "val"]:
        r = results[sp]
        print(f"\n[{sp.upper()}] Images: {r['total_images']} ({r['pos_images']} pos, {r['neg_images']} neg), Boxes: {r['total_boxes']}")
        print(f"  Swath aspect ratios: min={r['image_aspect_ratio_min']:.3f}, mean={r['image_aspect_ratio_mean']:.3f}, max={r['image_aspect_ratio_max']:.3f}")
        print(f"  Box normalized area: mean={r['area_norm_mean']:.4f}, median={r['area_norm_median']:.4f}, min={r['area_norm_min']:.6f}, max={r['area_norm_max']:.4f}")
        sb = r["size_breakdown"]
        print(f"  Size Breakdown: Tiny (<1%): {sb['tiny_count']} ({sb['tiny_pct']}%) | Small (1-5%): {sb['small_count']} ({sb['small_pct']}%) | Medium (5-20%): {sb['medium_count']} ({sb['medium_pct']}%) | Large (>=20%): {sb['large_count']} ({sb['large_pct']}%)")

    comb = results["train_plus_val_combined"]
    print(f"\n[COMBINED TRAIN+VAL] Total Boxes: {comb['total_boxes']}")
    print(f"  Tiny (<1% of swath):   {comb['tiny']['count']} ({comb['tiny']['pct']}%)")
    print(f"  Small (1-5% of swath): {comb['small']['count']} ({comb['small']['pct']}%)")
    print(f"  Medium (5-20%):        {comb['medium']['count']} ({comb['medium']['pct']}%)")
    print(f"  Large (>=20%):         {comb['large']['count']} ({comb['large']['pct']}%)")
    print(f"\nSaved analysis to: {out_json}")


if __name__ == "__main__":
    analyze_target_sizes()
