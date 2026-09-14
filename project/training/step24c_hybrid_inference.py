"""Step 24C — MarineEye Hybrid Full-Swath + Tiled Detection Pipeline

Combines:
1. Full-swath detection (YOLOv8n Acoustic) for medium/large context
2. Native-resolution tiled detection (YOLOv8s Tiled) for tiny/small targets
3. Coordinate remapping and intelligent IoU duplicate suppression / size gating.

Strictly operates on VALIDATION split during development and tuning.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_YOLO = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo"
RUNS_DIR = REPO_ROOT / "project" / "training" / "runs"

FULL_SWATH_WEIGHTS = RUNS_DIR / "marineeye_yolov8n_acoustic" / "weights" / "best.pt"
TILED_WEIGHTS = RUNS_DIR / "step24b_yolov8s_tiled" / "weights" / "best.pt"


def compute_iou(box1: List[float], box2: List[float]) -> float:
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: List[Dict[str, Any]], iou_thresh: float = 0.40) -> List[Dict[str, Any]]:
    if len(boxes) == 0:
        return []
    # Sort by conf desc
    sorted_boxes = sorted(boxes, key=lambda x: x["conf"], reverse=True)
    keep = []
    while len(sorted_boxes) > 0:
        current = sorted_boxes.pop(0)
        keep.append(current)
        remaining = []
        for b in sorted_boxes:
            if compute_iou(current["bbox"], b["bbox"]) <= iou_thresh:
                remaining.append(b)
        sorted_boxes = remaining
    return keep


class HybridDetector:
    def __init__(
        self,
        full_weights: Path = FULL_SWATH_WEIGHTS,
        tile_weights: Path = TILED_WEIGHTS,
        tile_size: int = 1024,
        tile_stride: int = 824,
        device: int = 0,
    ):
        self.full_model = YOLO(str(full_weights))
        self.tile_model = YOLO(str(tile_weights))
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.device = device

    def predict_full_swath(self, img_path: Path, conf: float) -> List[Dict[str, Any]]:
        res = self.full_model.predict(
            source=str(img_path),
            conf=conf,
            iou=0.45,
            imgsz=1024,
            device=self.device,
            verbose=False,
        )[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                coords = b.xyxy[0].cpu().numpy().tolist()
                c = float(b.conf[0].cpu().item())
                preds.append({
                    "bbox": coords,
                    "conf": c,
                    "source": "full",
                })
        return preds

    def predict_tiled(self, img_path: Path, conf: float) -> List[Dict[str, Any]]:
        with Image.open(img_path) as im:
            w, h = im.size

        x_steps = [0] if w <= self.tile_size else list(range(0, w - self.tile_size + 1, self.tile_stride))
        if len(x_steps) > 0 and x_steps[-1] + self.tile_size < w:
            x_steps.append(w - self.tile_size)

        y_steps = [0] if h <= self.tile_size else list(range(0, h - self.tile_size + 1, self.tile_stride))
        if len(y_steps) > 0 and y_steps[-1] + self.tile_size < h:
            y_steps.append(h - self.tile_size)

        raw_tile_preds = []
        for x0 in x_steps:
            for y0 in y_steps:
                x1 = min(w, x0 + self.tile_size)
                y1 = min(h, y0 + self.tile_size)

                with Image.open(img_path) as im:
                    tile = im.crop((x0, y0, x1, y1))
                    if tile.size != (self.tile_size, self.tile_size):
                        padded = Image.new("L", (self.tile_size, self.tile_size), color=0)
                        padded.paste(tile, (0, 0))
                        tile = padded

                res = self.tile_model.predict(
                    source=tile,
                    conf=conf,
                    iou=0.45,
                    imgsz=self.tile_size,
                    device=self.device,
                    verbose=False,
                )[0]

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
                        area_rel = (bw * bh) / (w * h + 1e-6)
                        raw_tile_preds.append({
                            "bbox": [gx1, gy1, gx2, gy2],
                            "conf": c,
                            "source": "tiled",
                            "area_rel": area_rel,
                            "tile_origin": (x0, y0),
                        })

        # NMS across tiles of the same swath
        merged_tile_preds = nms(raw_tile_preds, iou_thresh=0.40)
        return merged_tile_preds

    def predict_hybrid(
        self,
        img_path: Path,
        full_conf: float = 0.05,
        tile_conf: float = 0.15,
        fusion_iou: float = 0.35,
        max_tile_area_rel: float = 1.0,  # size-aware gating: ignore huge tiled boxes
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        full_preds = self.predict_full_swath(img_path, conf=full_conf)
        tile_preds = self.predict_tiled(img_path, conf=tile_conf)

        with Image.open(img_path) as im:
            swath_w, swath_h = im.size

        # Apply size-aware filter on tiled detections if requested
        valid_tile_preds = []
        for tp in tile_preds:
            bw = tp["bbox"][2] - tp["bbox"][0]
            bh = tp["bbox"][3] - tp["bbox"][1]
            area_rel = (bw * bh) / (swath_w * swath_h + 1e-6)
            if area_rel <= max_tile_area_rel:
                valid_tile_preds.append(tp)

        # Merge strategy:
        # Full-swath detections are primary (especially for medium/large).
        # Tiled detections add missing small targets.
        # If full and tiled overlap (IoU >= fusion_iou), suppress duplicate, keep higher conf.
        fused = list(full_preds)
        recovered_by_tiling = []
        duplicates_suppressed = 0

        for tp in valid_tile_preds:
            tb = tp["bbox"]
            has_overlap = False
            for fp_idx, fp in enumerate(full_preds):
                fb = fp["bbox"]
                iou = compute_iou(tb, fb)
                if iou >= fusion_iou:
                    has_overlap = True
                    duplicates_suppressed += 1
                    # If tiled detection has significantly higher confidence, update box/conf
                    if tp["conf"] > fp["conf"] + 0.10:
                        fused[fp_idx] = {
                            "bbox": tb,
                            "conf": tp["conf"],
                            "source": "hybrid_confirmed",
                        }
                    else:
                        fused[fp_idx]["source"] = "hybrid_confirmed"
                    break

            if not has_overlap:
                # Discovered by tiled detector alone!
                fused.append({
                    "bbox": tb,
                    "conf": tp["conf"],
                    "source": "tiled_recovery",
                })
                recovered_by_tiling.append(tp)

        # Final light NMS to ensure clean outputs
        final_boxes = nms(fused, iou_thresh=fusion_iou)

        meta_info = {
            "full_count": len(full_preds),
            "tile_count": len(valid_tile_preds),
            "fused_count": len(final_boxes),
            "duplicates_suppressed": duplicates_suppressed,
            "tiled_recoveries": len(recovered_by_tiling),
            "full_preds": full_preds,
            "tile_preds": valid_tile_preds,
            "fused_preds": final_boxes,
        }
        return final_boxes, meta_info


if __name__ == "__main__":
    detector = HybridDetector()
    val_images = sorted(list((CANONICAL_YOLO / "images" / "val").glob("*.png")))
    test_img = val_images[0]
    preds, info = detector.predict_hybrid(test_img, full_conf=0.05, tile_conf=0.15)
    print(f"Tested hybrid on {test_img.name}:")
    print(f"  Full preds: {info['full_count']}, Tiled preds: {info['tile_count']}, Fused: {info['fused_count']}")
