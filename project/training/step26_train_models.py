"""Step 26 Phase 3 — Controlled Model Experiments Training Runner

Trains YOLOv8s on controlled tile configurations:
- Candidate A: config_a_512  (imgsz=1024, mosaic=0, mixup=0, patience=25, epochs=100)
- Candidate B: config_b_768  (imgsz=1024, mosaic=0, mixup=0, patience=25, epochs=100)
- Candidate C: config_c_1024 (imgsz=1280, batch=4/2, mosaic=0, mixup=0, patience=25, epochs=100, if VRAM permits)

Saves checkpoints under:
- project/training/runs/step26_cand_a_512/
- project/training/runs/step26_cand_b_768/
- project/training/runs/step26_cand_c_1024/
"""

import sys
import os
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TILING_ROOT = REPO_ROOT / "project" / "training" / "runs" / "step26_tiling"
RUNS_DIR = REPO_ROOT / "project" / "training" / "runs"

AUG_PARAMS = {
    "hsv_h": 0.015,
    "hsv_s": 0.0,
    "hsv_v": 0.4,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 2.0,
    "perspective": 0.0,
    "flipud": 0.5,
    "fliplr": 0.5,
    "mosaic": 0.0,      # Strict rule: mosaic=0
    "mixup": 0.0,       # Strict rule: mixup=0
    "copy_paste": 0.0,
}


def train_candidate_a():
    print("\n" + "=" * 70)
    print("STARTING CANDIDATE A TRAINING: 512x512 Tiles @ 1024 imgsz")
    print("=" * 70)
    data_yaml = TILING_ROOT / "config_a_512" / "dataset.yaml"
    assert data_yaml.exists(), f"Missing dataset: {data_yaml}"

    model = YOLO("yolov8s.pt")
    out_name = "step26_cand_a_512"

    results = model.train(
        data=str(data_yaml),
        epochs=100,
        patience=25,
        batch=8,
        imgsz=1024,
        device=0,
        workers=4,
        seed=42,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        project=str(RUNS_DIR),
        name=out_name,
        exist_ok=True,
        save=True,
        val=True,
        plots=True,
        amp=True,
        **AUG_PARAMS
    )
    print(f"\nCompleted Candidate A training. Best weights: {RUNS_DIR / out_name / 'weights' / 'best.pt'}")
    return results


def train_candidate_b():
    print("\n" + "=" * 70)
    print("STARTING CANDIDATE B TRAINING: 768x768 Tiles @ 1024 imgsz")
    print("=" * 70)
    data_yaml = TILING_ROOT / "config_b_768" / "dataset.yaml"
    assert data_yaml.exists(), f"Missing dataset: {data_yaml}"

    model = YOLO("yolov8s.pt")
    out_name = "step26_cand_b_768"

    results = model.train(
        data=str(data_yaml),
        epochs=100,
        patience=25,
        batch=8,
        imgsz=1024,
        device=0,
        workers=4,
        seed=42,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        project=str(RUNS_DIR),
        name=out_name,
        exist_ok=True,
        save=True,
        val=True,
        plots=True,
        amp=True,
        **AUG_PARAMS
    )
    print(f"\nCompleted Candidate B training. Best weights: {RUNS_DIR / out_name / 'weights' / 'best.pt'}")
    return results


def train_candidate_c():
    print("\n" + "=" * 70)
    print("STARTING CANDIDATE C TRAINING: 1024x1024 Tiles @ 1280 imgsz")
    print("=" * 70)
    data_yaml = TILING_ROOT / "config_c_1024" / "dataset.yaml"
    assert data_yaml.exists(), f"Missing dataset: {data_yaml}"

    out_name = "step26_cand_c_1024"
    # Test if 1280 fits on RTX 4050 6GB with batch=4 or batch=2
    for batch_try in [4, 2]:
        print(f"Attempting Candidate C with batch={batch_try} at imgsz=1280...")
        try:
            torch.cuda.empty_cache()
            model = YOLO("yolov8s.pt")
            results = model.train(
                data=str(data_yaml),
                epochs=100,
                patience=25,
                batch=batch_try,
                imgsz=1280,
                device=0,
                workers=2,
                seed=42,
                deterministic=True,
                optimizer="AdamW",
                lr0=0.001,
                lrf=0.01,
                project=str(RUNS_DIR),
                name=out_name,
                exist_ok=True,
                save=True,
                val=True,
                plots=True,
                amp=True,
                **AUG_PARAMS
            )
            print(f"\nSuccessfully trained Candidate C. Best weights: {RUNS_DIR / out_name / 'weights' / 'best.pt'}")
            return results
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            err_str = str(e).lower()
            if "out of memory" in err_str or "cuda" in err_str:
                print(f"OOM encountered at imgsz=1280 with batch={batch_try}.")
                torch.cuda.empty_cache()
                continue
            else:
                print(f"Unexpected error during Candidate C training: {e}")
                raise e

    print("\n[HARDWARE LIMITATION DOCUMENTED]")
    print("RTX 4050 Laptop GPU (6GB VRAM) cannot safely sustain imgsz=1280 training without OOM.")
    print("Skipping Candidate C per protocol instruction.")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Step 26 candidate models.")
    parser.add_argument("--candidate", choices=["A", "B", "C", "ALL"], default="ALL", help="Which candidate to train.")
    args = parser.parse_args()

    if args.candidate == "A":
        train_candidate_a()
    elif args.candidate == "B":
        train_candidate_b()
    elif args.candidate == "C":
        train_candidate_c()
    elif args.candidate == "ALL":
        train_candidate_a()
        train_candidate_b()
        train_candidate_c()
