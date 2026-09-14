"""Step 26 Phase 4/6 — Controlled Lower Confidence Sweep for Candidates A & B on Validation
"""

from step26_val_evaluation import MultiScaleEvaluator, load_val_ground_truths

images, ground_truths, all_gts, total_gt, bg_images = load_val_ground_truths()
ev = MultiScaleEvaluator()

print("=" * 70)
print("CANDIDATE A (512x512) CONFIDENCE SWEEP")
print("=" * 70)
for tc in [0.03, 0.05, 0.08, 0.10, 0.12]:
    r = ev.evaluate_configuration(images, ground_truths, all_gts, total_gt, bg_images, ev.cand_a_model, 512, 384, full_conf=0.05, tile_conf=tc, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30)
    print(f"tc={tc:.2f}: P={r['precision']:.4f}, R={r['recall']:.4f}, F1={r['f1']:.4f}, TP={r['tp']}, FP={r['fp']}, FP_bg={r['fp_bg']}, SmallRec={r['size_recall']['small']['recall']}, LrgRec={r['size_recall']['large']['recall']}")

print("\n" + "=" * 70)
print("CANDIDATE B (768x768) CONFIDENCE SWEEP")
print("=" * 70)
for tc in [0.03, 0.05, 0.08, 0.10, 0.12]:
    r = ev.evaluate_configuration(images, ground_truths, all_gts, total_gt, bg_images, ev.cand_b_model, 768, 576, full_conf=0.05, tile_conf=tc, border_margin_pct=0.02, max_area_rel=0.10, fusion_iou=0.30)
    print(f"tc={tc:.2f}: P={r['precision']:.4f}, R={r['recall']:.4f}, F1={r['f1']:.4f}, TP={r['tp']}, FP={r['fp']}, FP_bg={r['fp_bg']}, SmallRec={r['size_recall']['small']['recall']}, LrgRec={r['size_recall']['large']['recall']}")
