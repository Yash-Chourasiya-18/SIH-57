import os
import sys
import json
import yaml
import math
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REVIEWS_JSON_PATH = os.path.join(REPO_ROOT, 'dataset', 'raw', 'AI4Shipwrecks', 'annotation_review', 'reviews.json')
CONFIG_YAML_PATH = os.path.join(REPO_ROOT, 'project', 'configs', 'marineeye_yolo.yaml')
YOLO_DIR_DEFAULT = os.path.join(REPO_ROOT, 'dataset', 'raw', 'AI4Shipwrecks', 'yolo')

def check_readiness(yolo_dir=YOLO_DIR_DEFAULT, reviews_path=REVIEWS_JSON_PATH, verbose=True):
    blockers = []
    warnings = []
    
    if verbose:
        print("=" * 70)
        print("MarineEye YOLO Dataset Readiness & Training Gatekeeper")
        print("=" * 70)

    # 1. Check Human Review Status in reviews.json
    review_stats = {}
    if not os.path.isfile(reviews_path):
        blockers.append(f"Review database missing at {reviews_path}. Cannot verify ground truth provenance.")
    else:
        with open(reviews_path, 'r', encoding='utf-8') as f:
            r_data = json.load(f)
        items = r_data.get('items', {})
        total_items = len(items)
        approved = sum(1 for v in items.values() if v.get('review_status') == 'approved')
        edited = sum(1 for v in items.values() if v.get('review_status') == 'edited')
        rejected = sum(1 for v in items.values() if v.get('review_status') == 'rejected')
        ambiguous = sum(1 for v in items.values() if v.get('review_status') == 'ambiguous')
        pending = sum(1 for v in items.values() if v.get('review_status') == 'pending')
        
        review_stats = {
            'total': total_items,
            'approved': approved,
            'edited': edited,
            'rejected': rejected,
            'ambiguous': ambiguous,
            'pending': pending
        }

        if pending > 0:
            blockers.append(f"Human review incomplete: {pending} of {total_items} swaths remain 'pending'. Training on unreviewed candidate proposals is strictly prohibited.")
        if ambiguous > 0:
            blockers.append(f"Unresolved archaeological sites: {ambiguous} swaths remain marked as 'ambiguous'. They must be explicitly reviewed before dataset finalization.")

    # 2. Check Final YOLO Dataset Structure (dataset/raw/AI4Shipwrecks/yolo/)
    data_yaml_path = os.path.join(yolo_dir, 'data.yaml')
    required_dirs = [
        os.path.join(yolo_dir, 'images', 'train'),
        os.path.join(yolo_dir, 'images', 'val'),
        os.path.join(yolo_dir, 'images', 'test'),
        os.path.join(yolo_dir, 'labels', 'train'),
        os.path.join(yolo_dir, 'labels', 'val'),
        os.path.join(yolo_dir, 'labels', 'test')
    ]

    if not os.path.isdir(yolo_dir):
        blockers.append(f"Final training dataset directory does not exist: {yolo_dir}. (The final dataset must be generated only AFTER 100% human review is complete).")
    else:
        if not os.path.isfile(data_yaml_path):
            blockers.append(f"Dataset definition file missing: {data_yaml_path}")
            
        for rd in required_dirs:
            if not os.path.isdir(rd):
                rel_rd = os.path.relpath(rd, REPO_ROOT)
                blockers.append(f"Required partition directory missing: {rel_rd}")

    # 3. Check Images and Labels if directories exist
    if os.path.isdir(yolo_dir):
        for sp in ['train', 'val', 'test']:
            sp_img_dir = os.path.join(yolo_dir, 'images', sp)
            sp_lbl_dir = os.path.join(yolo_dir, 'labels', sp)
            
            if os.path.isdir(sp_img_dir) and os.path.isdir(sp_lbl_dir):
                imgs = {os.path.splitext(f)[0] for f in os.listdir(sp_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))}
                lbls = {os.path.splitext(f)[0] for f in os.listdir(sp_lbl_dir) if f.endswith('.txt')}
                
                missing_lbls = imgs - lbls
                orphan_lbls = lbls - imgs
                
                if missing_lbls:
                    blockers.append(f"{sp} split: {len(missing_lbls)} images lack corresponding label files.")
                if orphan_lbls:
                    blockers.append(f"{sp} split: {len(orphan_lbls)} label files lack corresponding images.")
                    
                # Inspect label files
                for lf_name in os.listdir(sp_lbl_dir):
                    if not lf_name.endswith('.txt'): continue
                    lf_path = os.path.join(sp_lbl_dir, lf_name)
                    with open(lf_path, 'r', encoding='utf-8') as lf:
                        lines = [l.strip() for l in lf.readlines() if l.strip()]
                    for l_idx, line in enumerate(lines):
                        parts = line.split()
                        if len(parts) != 5:
                            blockers.append(f"{lf_name} line {l_idx+1}: Expected 5 fields, got {len(parts)}: '{line}'")
                            continue
                        cls_id, xc_str, yc_str, w_str, h_str = parts
                        if cls_id != '0':
                            blockers.append(f"{lf_name} line {l_idx+1}: Invalid class ID '{cls_id}'. Expected '0' (Ship Debris).")
                        try:
                            xc, yc, w, h = float(xc_str), float(yc_str), float(w_str), float(h_str)
                            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                                blockers.append(f"{lf_name} line {l_idx+1}: Normalized coordinates out of [0, 1] bounds.")
                        except ValueError:
                            blockers.append(f"{lf_name} line {l_idx+1}: Non-numeric coordinate values.")

    # 4. Print Report
    if verbose:
        print("\n--- HUMAN REVIEW PROGRESS ---")
        if review_stats:
            print(f"Total Swaths:        {review_stats['total']}")
            print(f"Reviewed Approved:   {review_stats['approved']}")
            print(f"Reviewed Edited:     {review_stats['edited']}")
            print(f"Reviewed Rejected:   {review_stats['rejected']} (verified negative backgrounds)")
            print(f"Ambiguous Pending:   {review_stats['ambiguous']}")
            print(f"Reviews Pending:     {review_stats['pending']}")
            pct = ((review_stats['total'] - review_stats['pending']) / review_stats['total']) * 100.0
            print(f"Review Completion:   {pct:.1f}%")
        else:
            print("No review statistics available.")

        print("\n--- FINAL DATASET DIRECTORY STATUS ---")
        print(f"Target Path: {yolo_dir}")
        print(f"Directory Exists: {'YES' if os.path.isdir(yolo_dir) else 'NO'}")

        print("\n--- READINESS VERDICT ---")
        if not blockers:
            print("\n>>> DATASET STATUS: READY FOR TRAINING <<<")
            print("All human reviews are complete, labels are verified, and dataset partitions exist.")
        else:
            print("\n>>> DATASET STATUS: NOT READY <<<")
            print(f"Found {len(blockers)} blocking conditions preventing training execution:\n")
            for i, b in enumerate(blockers, 1):
                print(f"  {i}. [BLOCKER] {b}")

    return len(blockers) == 0, blockers, warnings

if __name__ == "__main__":
    is_ready, blockers, warnings = check_readiness()
    if not is_ready:
        sys.exit(1)
    else:
        sys.exit(0)
