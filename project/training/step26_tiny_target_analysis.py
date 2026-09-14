"""Step 26 Phase 1 — Training-Set Tiny & Small Target Analysis

Analyzes all positive ground-truth targets in the TRAINING SPLIT ONLY.
Computes geometric distributions, aspect ratios, pixel dimensions,
and expected dimensions under multi-scale network inputs (768, 1024, 1280, 1536).

Output: project/training/runs/step26_analysis/tiny_target_distribution.json
"""

import json
from pathlib import Path
from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
OUTPUT_DIR = REPO_ROOT / "project" / "training" / "runs" / "step26_analysis"


def analyze_train_targets():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = CANONICAL_YOLO / "images" / "train"
    lbl_dir = CANONICAL_YOLO / "labels" / "train"

    images = sorted(list(img_dir.glob("*.png")))
    assert len(images) == 137, f"Expected 137 train images, found {len(images)}"

    all_targets = []
    category_counts = {"tiny": 0, "small": 0, "medium": 0, "large": 0}

    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        with Image.open(img_path) as im:
            im_w, im_h = im.size

        with open(lbl_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id, xc, yc, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                
                # Pixel coordinates in native swath
                px_w = bw * im_w
                px_h = bh * im_h
                px_area = px_w * px_h
                rel_area = bw * bh
                aspect_ratio = px_w / (px_h + 1e-6)

                if rel_area < 0.01:
                    cat = "tiny"
                elif rel_area < 0.05:
                    cat = "small"
                elif rel_area < 0.20:
                    cat = "medium"
                else:
                    cat = "large"

                category_counts[cat] += 1

                # Multi-scale expected dimensions (letterbox / direct resize)
                # When resizing entire image to target size S x S:
                # scale = min(S / im_w, S / im_h)
                def get_scaled_dims(target_size):
                    scale = min(target_size / im_w, target_size / im_h)
                    return {
                        "expected_width_px": round(px_w * scale, 2),
                        "expected_height_px": round(px_h * scale, 2),
                        "expected_area_px": round((px_w * scale) * (px_h * scale), 2),
                    }

                target_data = {
                    "image": img_path.name,
                    "target_idx": line_idx,
                    "category": cat,
                    "relative_area": round(rel_area, 6),
                    "relative_width": round(bw, 6),
                    "relative_height": round(bh, 6),
                    "native_pixel_width": round(px_w, 2),
                    "native_pixel_height": round(px_h, 2),
                    "native_pixel_area": round(px_area, 2),
                    "aspect_ratio": round(aspect_ratio, 4),
                    "source_image_size": [im_w, im_h],
                    "multi_scale_downsampled": {
                        "768": get_scaled_dims(768),
                        "1024": get_scaled_dims(1024),
                        "1280": get_scaled_dims(1280),
                        "1536": get_scaled_dims(1536),
                    }
                }
                all_targets.append(target_data)

    tiny_and_small = [t for t in all_targets if t["category"] in ["tiny", "small"]]
    tiny_only = [t for t in all_targets if t["category"] == "tiny"]
    small_only = [t for t in all_targets if t["category"] == "small"]

    def compute_summary_stats(targets_subset):
        if not targets_subset:
            return {}
        widths = [t["native_pixel_width"] for t in targets_subset]
        heights = [t["native_pixel_height"] for t in targets_subset]
        areas = [t["native_pixel_area"] for t in targets_subset]
        rel_areas = [t["relative_area"] for t in targets_subset]
        aspects = [t["aspect_ratio"] for t in targets_subset]
        
        # 1024 expected dims
        w_1024 = [t["multi_scale_downsampled"]["1024"]["expected_width_px"] for t in targets_subset]
        h_1024 = [t["multi_scale_downsampled"]["1024"]["expected_height_px"] for t in targets_subset]

        return {
            "count": len(targets_subset),
            "native_pixel_width": {
                "min": round(float(np.min(widths)), 1),
                "mean": round(float(np.mean(widths)), 1),
                "median": round(float(np.median(widths)), 1),
                "max": round(float(np.max(widths)), 1),
            },
            "native_pixel_height": {
                "min": round(float(np.min(heights)), 1),
                "mean": round(float(np.mean(heights)), 1),
                "median": round(float(np.median(heights)), 1),
                "max": round(float(np.max(heights)), 1),
            },
            "native_pixel_area": {
                "min": round(float(np.min(areas)), 1),
                "mean": round(float(np.mean(areas)), 1),
                "median": round(float(np.median(areas)), 1),
                "max": round(float(np.max(areas)), 1),
            },
            "relative_area": {
                "min": round(float(np.min(rel_areas)), 6),
                "mean": round(float(np.mean(rel_areas)), 6),
                "max": round(float(np.max(rel_areas)), 6),
            },
            "aspect_ratio": {
                "mean": round(float(np.mean(aspects)), 2),
                "median": round(float(np.median(aspects)), 2),
            },
            "expected_at_1024_full_swath": {
                "mean_width_px": round(float(np.mean(w_1024)), 1),
                "mean_height_px": round(float(np.mean(h_1024)), 1),
                "min_width_px": round(float(np.min(w_1024)), 1),
                "min_height_px": round(float(np.min(h_1024)), 1),
            }
        }

    report = {
        "dataset_split": "train",
        "total_images_analyzed": len(images),
        "total_targets_found": len(all_targets),
        "target_category_breakdown": category_counts,
        "tiny_target_stats": compute_summary_stats(tiny_only),
        "small_target_stats": compute_summary_stats(small_only),
        "tiny_and_small_combined_stats": compute_summary_stats(tiny_and_small),
        "detailed_tiny_and_small_targets": tiny_and_small,
    }

    out_file = OUTPUT_DIR / "tiny_target_distribution.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 70)
    print("PHASE 1 — TRAINING-SET TARGET SCALE ANALYSIS")
    print("=" * 70)
    print(f"Total training targets: {len(all_targets)}")
    print(f"  Tiny   (<1% area):   {category_counts['tiny']} ({category_counts['tiny']/len(all_targets)*100:.1f}%)")
    print(f"  Small  (1-5% area):  {category_counts['small']} ({category_counts['small']/len(all_targets)*100:.1f}%)")
    print(f"  Medium (5-20% area): {category_counts['medium']} ({category_counts['medium']/len(all_targets)*100:.1f}%)")
    print(f"  Large  (>=20% area): {category_counts['large']} ({category_counts['large']/len(all_targets)*100:.1f}%)")
    print("\nTiny Target Dimensions (Native vs Full-Swath 1024 Resized):")
    if category_counts['tiny'] > 0:
        ts = report["tiny_target_stats"]
        print(f"  Native width:  min={ts['native_pixel_width']['min']}px, mean={ts['native_pixel_width']['mean']}px, max={ts['native_pixel_width']['max']}px")
        print(f"  Native height: min={ts['native_pixel_height']['min']}px, mean={ts['native_pixel_height']['mean']}px, max={ts['native_pixel_height']['max']}px")
        print(f"  Resized 1024:  mean_w={ts['expected_at_1024_full_swath']['mean_width_px']}px, min_w={ts['expected_at_1024_full_swath']['min_width_px']}px")
    print(f"\nReport written to: {out_file}")


if __name__ == "__main__":
    analyze_train_targets()
