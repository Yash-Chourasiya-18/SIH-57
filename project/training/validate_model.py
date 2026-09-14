import os
import sys
import argparse
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CONFIG_DEFAULT = os.path.join(REPO_ROOT, 'project', 'configs', 'marineeye_yolo.yaml')
DEFAULT_WEIGHTS = os.path.join(REPO_ROOT, 'project', 'training', 'runs', 'marineeye_ship_debris_baseline', 'weights', 'best.pt')
BACKEND_WEIGHTS = os.path.join(REPO_ROOT, 'project', 'backend', 'models', 'marineeye_yolo.pt')

def validate_model(weights_path=None, config_path=CONFIG_DEFAULT, split='val', imgsz=1024, device='auto'):
    print("=" * 70)
    print(f"MarineEye YOLO Model Validation ({split.upper()} Split)")
    print("=" * 70)

    if weights_path is None:
        if os.path.isfile(DEFAULT_WEIGHTS):
            weights_path = DEFAULT_WEIGHTS
        elif os.path.isfile(BACKEND_WEIGHTS):
            weights_path = BACKEND_WEIGHTS
        else:
            weights_path = DEFAULT_WEIGHTS

    # 1. Check weights existence
    if not os.path.isfile(weights_path):
        print(f"\n[ERROR] Model weights not found at: {weights_path}")
        print("Training must be executed before model validation can be run.")
        print("Run 'python project/training/train_yolo.py' once dataset review is complete.")
        sys.exit(1)

    # 2. Check config and dataset
    if not os.path.isfile(config_path):
        print(f"[ERROR] Config file not found at: {config_path}")
        sys.exit(1)
        
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
        
    dataset_yaml = os.path.join(REPO_ROOT, cfg['dataset']['path'].replace('/', os.sep))
    if not os.path.isfile(dataset_yaml):
        print(f"[ERROR] Dataset definition not found: {dataset_yaml}")
        sys.exit(1)

    print(f"Loading weights: {weights_path}")
    print(f"Dataset definition: {dataset_yaml}")
    print(f"Evaluation split: {split}")

    try:
        from ultralytics import YOLO
        import torch
        if str(device).lower() == 'auto' or device is None:
            device = 0 if torch.cuda.is_available() else 'cpu'
    except ImportError:
        print("[ERROR] 'ultralytics' package not installed.")
        print("Install via: pip install -r project/backend/requirements-yolo.txt")
        sys.exit(1)

    model = YOLO(weights_path)
    val_out_dir = os.path.join(REPO_ROOT, 'project', 'training', 'runs', 'val')
    metrics = model.val(
        data=dataset_yaml,
        split=split,
        imgsz=imgsz,
        device=device,
        project=val_out_dir,
        name=f"marineeye_{split}",
        exist_ok=True
    )

    print("\n--- VALIDATION RESULTS ---")
    print(f"Class:           Ship Debris")
    print(f"Precision:       {metrics.box.p[0]:.4f}" if len(metrics.box.p) > 0 else "N/A")
    print(f"Recall:          {metrics.box.r[0]:.4f}" if len(metrics.box.r) > 0 else "N/A")
    print(f"mAP @ 0.50:      {metrics.box.map50:.4f}")
    print(f"mAP @ 0.50:0.95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate MarineEye YOLO Model on Validation Split")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to .pt model weights")
    parser.add_argument("--config", default=CONFIG_DEFAULT, help="Path to marineeye_yolo.yaml")
    parser.add_argument("--split", default="val", choices=["val", "test", "train"], help="Split to evaluate")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image resolution")
    parser.add_argument("--device", default="auto", help="Compute device ('cpu', '0')")
    args = parser.parse_args()

    validate_model(
        weights_path=args.weights,
        config_path=args.config,
        split=args.split,
        imgsz=args.imgsz,
        device=args.device
    )
