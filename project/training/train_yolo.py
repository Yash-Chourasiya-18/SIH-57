import os
import sys
import argparse
import yaml
import shutil

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)

from project.training.check_dataset_readiness import check_readiness

CONFIG_DEFAULT = os.path.join(REPO_ROOT, 'project', 'configs', 'marineeye_yolo.yaml')

def train_model(config_path=CONFIG_DEFAULT, overrides=None, dry_run=False):
    print("=" * 70)
    print("MarineEye YOLO Single-Class Detector Training Pipeline")
    print("=" * 70)

    # 1. Load configuration
    if not os.path.isfile(config_path):
        print(f"Error: Configuration file not found at {config_path}")
        sys.exit(1)
        
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Apply overrides
    if overrides:
        if overrides.get('epochs'): cfg['training']['epochs'] = overrides['epochs']
        if overrides.get('batch'): cfg['training']['batch_size'] = overrides['batch']
        if overrides.get('imgsz'): cfg['training']['imgsz'] = overrides['imgsz']
        if overrides.get('device'): cfg['training']['device'] = overrides['device']

    dataset_yaml_path = os.path.join(REPO_ROOT, cfg['dataset']['path'].replace('/', os.sep))
    yolo_dir = os.path.dirname(dataset_yaml_path)

    # 2. Gatekeeper: Run readiness check
    skip_check = overrides.get('skip_readiness_check', False) if overrides else False
    if not skip_check:
        print("\n[STEP 1/3] Running Dataset Readiness & Integrity Gatekeeper...")
        is_ready, blockers, _ = check_readiness(yolo_dir=yolo_dir, verbose=True)
        if not is_ready:
            print("\n" + "!" * 70)
            print("TRAINING HALTED: Dataset readiness check failed.")
            print("Cannot start training on incomplete or unverified annotations.")
            print("Complete human review of all swaths before launching training.")
            print("!" * 70)
            sys.exit(1)
    else:
        print("\n[WARNING] Dataset readiness check skipped via --skip-readiness-check.")

    if dry_run:
        print("\n[DRY RUN] Configuration validated successfully. Training execution skipped.")
        return

    # 3. Model Training (Executed only once dataset is 100% verified)
    print("\n[STEP 2/3] Initializing Ultralytics YOLO Engine...")
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: 'ultralytics' package not installed.")
        print("Install training dependencies via: pip install -r project/backend/requirements-yolo.txt")
        sys.exit(1)

    model_arch = cfg['model']['architecture']
    print(f"Loading base architecture: {model_arch}")
    model = YOLO(model_arch)

    dev = cfg['training']['device']
    if str(dev).lower() == 'auto' or dev is None:
        import torch
        dev = 0 if torch.cuda.is_available() else 'cpu'

    train_args = {
        'data': dataset_yaml_path,
        'epochs': cfg['training']['epochs'],
        'batch': cfg['training']['batch_size'],
        'imgsz': cfg['training']['imgsz'],
        'device': dev,
        'workers': cfg['training']['workers'],
        'seed': cfg['training']['seed'],
        'deterministic': cfg['training']['deterministic'],
        'optimizer': cfg['training']['optimizer'],
        'lr0': cfg['training']['lr0'],
        'lrf': cfg['training']['lrf'],
        'momentum': cfg['training']['momentum'],
        'weight_decay': cfg['training']['weight_decay'],
        'warmup_epochs': cfg['training']['warmup_epochs'],
        'patience': cfg['training']['patience'],
        'save': cfg['training']['save'],
        'save_period': cfg['training']['save_period'],
        'val': cfg['training']['val'],
        'plots': cfg['training']['plots'],
        'project': os.path.join(REPO_ROOT, cfg['output']['project']),
        'name': cfg['output']['name'],
        'exist_ok': cfg['output']['exist_ok']
    }

    # Add acoustic augmentations
    for aug_k, aug_v in cfg.get('augmentation', {}).items():
        train_args[aug_k] = aug_v

    print("\n[STEP 3/3] Commencing Model Training...")
    results = model.train(**train_args)
    print("\nTraining completed successfully.")

    # Identify best model checkpoint
    best_pt = os.path.join(train_args['project'], train_args['name'], 'weights', 'best.pt')
    last_pt = os.path.join(train_args['project'], train_args['name'], 'weights', 'last.pt')
    
    if os.path.isfile(best_pt):
        print(f"\n[CHECKPOINT] Best model checkpoint saved to: {best_pt}")
        print(f"[CHECKPOINT] Last model checkpoint saved to: {last_pt}")
        print("[NOTICE] Deployment to project/backend/models/marineeye_yolo.pt will be performed ONLY AFTER validation and test evaluation.")
    else:
        print(f"\n[WARNING] Checkpoint not found at expected path: {best_pt}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MarineEye YOLO Single-Class Training Pipeline")
    parser.add_argument("--config", default=CONFIG_DEFAULT, help="Path to marineeye_yolo.yaml")
    parser.add_argument("--epochs", type=int, help="Override training epochs")
    parser.add_argument("--batch", type=int, help="Override batch size")
    parser.add_argument("--imgsz", type=int, help="Override image resolution")
    parser.add_argument("--device", help="Override compute device ('cpu', '0')")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without training")
    parser.add_argument("--skip-readiness-check", action="store_true", help="Bypass dataset readiness gatekeeper")
    args = parser.parse_args()

    overrides = {
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'skip_readiness_check': args.skip_readiness_check
    }

    train_model(config_path=args.config, overrides=overrides, dry_run=args.dry_run)
